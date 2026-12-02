#!/usr/bin/env bash
# Run the whole pipeline for one config. Needs GPUs and the models named in the config.
# Usage: bash run_all.sh configs/medqa_k5.yaml [SCHEME]     (SMOKE=1 for a tiny run)
# Settings are read from pipeline.env if it exists (see the README).
set -euo pipefail
cd "$(dirname "$0")"

CFG=${1:?usage: bash run_all.sh CONFIG [SCHEME]}
SCHEME=${2:-}
if [ -f pipeline.env ]; then
  # shellcheck disable=SC1091
  source pipeline.env
fi
for d in "${TMPDIR:-}" "${HF_HOME:-}" "${VLLM_CACHE_ROOT:-}" "${TORCHINDUCTOR_CACHE_DIR:-}" "${TRITON_CACHE_DIR:-}" "${XDG_CACHE_HOME:-}"; do
  if [ -n "$d" ]; then mkdir -p "$d"; fi
done

PY=${PYTHON:-python}
BACKEND=${BACKEND:-vllm}
GPU_70B=${GPU_70B:-0,1}
GPU_GEN=${GPU_GEN:-0}
GPU_ATK=${GPU_ATK:-0}
TP_70B=${TP_70B:-2}
EMBED_DEVICE=${EMBED_DEVICE:-cpu}
SMOKE=${SMOKE:-0}
SMOKE_ITEMS=${SMOKE_ITEMS:-600}
RUN_04=${RUN_04:-1}

SETS=()
if [ -n "${PRIVSEQ_DATA_DIR:-}" ]; then SETS+=(--set "paths.data_dir=$PRIVSEQ_DATA_DIR"); fi
if [ -n "${PRIVSEQ_CACHE_DIR:-}" ]; then SETS+=(--set "paths.cache_dir=$PRIVSEQ_CACHE_DIR"); fi
if [ -n "${PRIVSEQ_OUTPUT_DIR:-}" ]; then SETS+=(--set "paths.output_dir=$PRIVSEQ_OUTPUT_DIR"); fi
LIMIT=(); TUPLES=(); MAXT=(); SMALL=()
if [ "$SMOKE" = 1 ]; then
  SETS+=(--set pool_size=200 --set M=20 --set "seeds=[0]" --set sessions.per_category=2
         --set sessions.calibration_tuples=1 --set pool.seeds_per_category=2 --set pool.distant_calls=1
         --set "pool.subset_sizes=[]" --set cost.reference_per_category=2 --set paths.output_dir=outputs_smoke)
  LIMIT=(--limit "$SMOKE_ITEMS"); TUPLES=(--tuples 0 1); MAXT=(--max-tuples 1); SMALL=(--allow-small-pool)
fi

# domain, scheme (SCHEME or the domain default), work dir name, data_dir, run directory and
# number of text-adversary tiers of the resolved config
read -r DOMAIN SCHEME STEM DATA_DIR RUN_DIR N_TIERS < <($PY -c '
import sys
from privseq.config import load_config
from privseq.layout import default_scheme_path, work_dir_name
cfg = load_config(sys.argv[2], [a for a in sys.argv[3:] if a != "--set"])
scheme = sys.argv[1] or default_scheme_path(cfg.domain)
print(cfg.domain, scheme, work_dir_name(cfg, scheme), cfg.paths.data_dir, cfg.output_path(),
      len(cfg.models.text_adversary_models()))
' "$SCHEME" "$CFG" ${SETS[@]+"${SETS[@]}"})
if [ "$SMOKE" = 1 ]; then WORK="$DATA_DIR/smoke/$DOMAIN/$STEM"; else WORK="$DATA_DIR/labeled/$DOMAIN/$STEM"; fi

COMMON=(--config "$CFG" ${SETS[@]+"${SETS[@]}"})
LAYOUT=(--scheme "$SCHEME" --work-dir "$WORK")
LLM=(--backend "$BACKEND")

run() {  # run GPUS command...
  local gpus=$1; shift
  echo "=== [$(date '+%F %T')] CUDA_VISIBLE_DEVICES=$gpus $*" >&2
  CUDA_VISIBLE_DEVICES="$gpus" "$@"
}

echo "config $CFG, scheme $SCHEME, work dir $WORK, run dir $RUN_DIR, backend $BACKEND, smoke $SMOKE" >&2

run "" "$PY" scripts/01_download_data.py "${COMMON[@]}"
run "$GPU_70B" "$PY" scripts/01b_label.py "${COMMON[@]}" --scheme "$SCHEME" --output-dir "$WORK" \
    "${LLM[@]}" --tensor-parallel-size "$TP_70B" ${LIMIT[@]+"${LIMIT[@]}"}
run "$GPU_70B" "$PY" scripts/01c_prefilter.py "${COMMON[@]}" "${LAYOUT[@]}" "${LLM[@]}" \
    --tensor-parallel-size "$TP_70B" ${LIMIT[@]+"${LIMIT[@]}"}
run "" "$PY" scripts/01d_sessions.py "${COMMON[@]}" "${LAYOUT[@]}"
run "$GPU_GEN" "$PY" scripts/02_build_pool.py "${COMMON[@]}" "${LAYOUT[@]}" "${LLM[@]}" \
    --embed-device "$EMBED_DEVICE" ${SMALL[@]+"${SMALL[@]}"}
run "$GPU_70B" "$PY" scripts/03_cache_answers.py "${COMMON[@]}" "${LAYOUT[@]}" "${LLM[@]}" --tensor-parallel-size "$TP_70B"
run "$GPU_70B" "$PY" scripts/03b_reference_answers.py "${COMMON[@]}" "${LAYOUT[@]}" "${LLM[@]}" \
    --tensor-parallel-size "$TP_70B" --embed-device "$EMBED_DEVICE"
if [ "$RUN_04" != 0 ]; then
  run "$GPU_GEN" "$PY" scripts/04_cost_tables.py "${COMMON[@]}" "${LAYOUT[@]}" "${LLM[@]}" \
      --embed-device "$EMBED_DEVICE" ${TUPLES[@]+"${TUPLES[@]}"}
fi
run "$GPU_GEN" "$PY" scripts/05_run_mechanisms.py "${COMMON[@]}" "${LAYOUT[@]}" "${LLM[@]}" \
    --embed-device "$EMBED_DEVICE" ${MAXT[@]+"${MAXT[@]}"}
# 05b: external answers to the redaction / paraphrase releases (no-op when neither is listed)
run "$GPU_70B" "$PY" scripts/05b_external_answers.py "${COMMON[@]}" "${LAYOUT[@]}" "${LLM[@]}" \
    --tensor-parallel-size "$TP_70B"
run "$GPU_GEN" "$PY" scripts/06_integrate.py "${COMMON[@]}" "${LAYOUT[@]}" "${LLM[@]}"
if [ "$N_TIERS" -gt 1 ]; then  # several text-adversary tiers (may include a 70B model)
  run "$GPU_70B" "$PY" scripts/07_attack.py "${COMMON[@]}" "${LAYOUT[@]}" "${LLM[@]}" --tensor-parallel-size "$TP_70B"
else
  run "$GPU_ATK" "$PY" scripts/07_attack.py "${COMMON[@]}" "${LAYOUT[@]}" "${LLM[@]}"
fi
run "" "$PY" scripts/08_metrics.py "${COMMON[@]}" "${LAYOUT[@]}"
run "$GPU_GEN" "$PY" scripts/10_coverage.py "${COMMON[@]}" "${LAYOUT[@]}" "${LLM[@]}" --embed-device "$EMBED_DEVICE"
run "" "$PY" scripts/11_cost_vs_accuracy.py "${COMMON[@]}" "${LAYOUT[@]}"
run "" "$PY" scripts/12_paired_diff.py "${COMMON[@]}" "${LAYOUT[@]}"
echo "done: $RUN_DIR/metrics.csv, coverage_summary.csv, cost_vs_accuracy_summary.csv, paired_diff.csv" >&2
