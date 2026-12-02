#!/usr/bin/env bash
# Build the two synthetic figures (Figure 3 and Figure 8) into ./figures/.
# Quick mode for Figure 8: FIG8_ROLLOUTS=15000 ./run_synthetic.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${ROOT}/figures"
PY="${PYTHON:-python}"
mkdir -p "${OUT}"

echo "== Figure 3: constraint tradeoff"
(cd "${ROOT}/synthetic/constraint_tradeoff" && "${PY}" make_fig3.py --out "${OUT}")

echo "== Figure 8: guarantee validation"
(cd "${ROOT}/synthetic/guarantee_validation" && "${PY}" make_fig8.py --out "${OUT}" --rollouts "${FIG8_ROLLOUTS:-100000}")

echo "Done. Figures are in ${OUT}"
