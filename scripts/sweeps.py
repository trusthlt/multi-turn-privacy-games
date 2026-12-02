#!/usr/bin/env python
# Write the resolved configs and the command list of a sweep.
from __future__ import annotations

import argparse
import copy
import itertools
import logging
import re
import shlex
from pathlib import Path

import yaml

from privseq.config import build_config, model_short_name
from privseq.io import write_text_atomic
from privseq.logging_utils import setup_logging

logger = logging.getLogger("sweeps")

ALLOWED_SWEEP_KEYS = {"name", "bases", "grid", "W0", "set", "set_if_skewed", "tiers"}
TIERS_VALUES = ("first",)  # `tiers: first` = 07 runs only the first text-adversary tier
# (per-run CSV of 10 / 11, combined file name) for the extra 09_aggregate lines
ANALYSIS_SUMMARIES = [
    ("coverage_summary.csv", "sweep_coverage.csv"),
    ("cost_vs_accuracy_summary.csv", "sweep_cost_vs_accuracy.csv"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write the resolved configs and the command list of a sweep.", formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweeps", default="configs/sweeps.yaml", help="Sweep file. Default: configs/sweeps.yaml.")
    parser.add_argument("--output-dir", default=None, help="Where to write the configs. Default: output_dir of the sweep file.")
    parser.add_argument(
        "--commands", default=None, help="Shell file to write. Default: commands_file of the sweep file."
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level (DEBUG, INFO, WARNING). Default: INFO.")
    return parser.parse_args()


def set_dotted(raw: dict, key: str, value) -> None:
    node = raw
    parts = key.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def skewed_prior(W0: float, K: int):
    """[W0, (1 - W0)/(K - 1), ...]; the uniform prior when W0 = 1/K."""
    if abs(W0 - 1.0 / K) < 1e-12:
        return "uniform"
    if not 1.0 / K < W0 < 1.0:
        raise ValueError(f"W0={W0} must lie in (1/K, 1) for K={K}")
    rest = (1.0 - W0) / (K - 1)
    return [W0] + [rest] * (K - 1)


def tag(value) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", str(value)).strip("-")


def cells(sweep: dict, base_raw: dict):
    """Yield (cell tag, raw config dict) for one sweep applied to one base.

    `set_if_skewed` entries are applied only to W0 cells whose W0 != 1/K (a skewed
    prior), so the W0 = 1/K cell stays identical to the uniform-prior run.
    """
    grid = sweep.get("grid") or {}
    keys = list(grid)
    points = list(itertools.product(*(grid[k] for k in keys))) if keys else [()]
    w0s = sweep.get("W0") or [None]
    for point in points:
        for W0 in w0s:
            raw = copy.deepcopy(base_raw)
            for k, v in (sweep.get("set") or {}).items():
                set_dotted(raw, k, v)
            parts = []
            for k, v in zip(keys, point):
                set_dotted(raw, k, v)
                parts.append(f"{k.split('.')[-1]}{tag(v)}")
            if W0 is not None:
                raw["prior"] = skewed_prior(float(W0), int(raw.get("K", 5)))
                parts.append(f"W0-{tag(W0)}")
                if raw["prior"] != "uniform":
                    for k, v in (sweep.get("set_if_skewed") or {}).items():
                        set_dotted(raw, k, v)
            yield "_".join(parts) or "base", raw


TEXT_ANSWER_MECHANISMS = ("redaction", "paraphrase")
LP_ANALYSIS_EXCLUDED = ("raw", "local_only", "redaction", "paraphrase")  # 10 and 11 skip these
TP_70B_ARG = '--tensor-parallel-size "${TP_70B:-2}"'


def script_line(script: str, cfg_path: Path, scheme: str, extra: list[str], gpu_var: str | None,
                raw_suffix: str = "") -> str:
    """One command line; `raw_suffix` is appended unquoted (shell variables)."""
    args = ["python", f"scripts/{script}", "--config", str(cfg_path), "--scheme", scheme, *extra]
    default = "0,1" if gpu_var == "GPU_70B" else "0"
    prefix = f'CUDA_VISIBLE_DEVICES="${{{gpu_var}:-{default}}}" ' if gpu_var else ""
    return prefix + " ".join(shlex.quote(a) for a in args) + (f" {raw_suffix}" if raw_suffix else "")


def cell_lines(cfg, path: Path, scheme: str, backend_args: list[str], only: list[str] | None = None,
               first_tier_only: bool = False) -> list[str]:
    """Command lines of one cell; `only` restricts 05/05b/06/07/10/11 to these mechanisms (08 always covers the run).

    `first_tier_only` (sweep key `tiers: first`): 07 gets `--tiers <short name of the first tier>` and runs on
    GPU_ATK without a tensor-parallel argument.
    """
    mechs = list(only) if only is not None else list(cfg.mechanisms)
    sel = ["--mechanisms", *mechs] if only is not None else []
    lp = [m for m in mechs if m not in LP_ANALYSIS_EXCLUDED]
    lp_sel = ["--mechanisms", *lp] if only is not None else []
    many_tiers = len(cfg.models.text_adversary_models()) > 1 and not first_tier_only
    tier_sel = ["--tiers", model_short_name(cfg.models.text_adversary_models()[0])] if first_tier_only else []
    lines = [script_line("05_run_mechanisms.py", path, scheme, backend_args + sel, "GPU_GEN")]
    text_mechs = [m for m in mechs if m in TEXT_ANSWER_MECHANISMS]
    if text_mechs:
        lines.append(script_line("05b_external_answers.py", path, scheme,
                                 backend_args + (["--mechanisms", *text_mechs] if only is not None else []),
                                 "GPU_70B", TP_70B_ARG))
    lines.append(script_line("06_integrate.py", path, scheme, backend_args + sel, "GPU_GEN"))
    if many_tiers:
        lines.append(script_line("07_attack.py", path, scheme, backend_args + sel, "GPU_70B", TP_70B_ARG))
    else:
        lines.append(script_line("07_attack.py", path, scheme, backend_args + sel + tier_sel, "GPU_ATK"))
    lines.append(script_line("08_metrics.py", path, scheme, [], None))
    if lp:
        lines.append(script_line("10_coverage.py", path, scheme, backend_args + lp_sel, "GPU_GEN"))
        lines.append(script_line("11_cost_vs_accuracy.py", path, scheme, lp_sel, None))
    return lines


def base_configs(spec: dict) -> list[tuple[Path, object]]:
    """(config path, Config) of every base: the top-level `bases` and every sweep's own `bases`.

    Built as written in the base file (its own mechanisms and seeds): these are the runs
    run_all.sh makes, so a sweep cell that resolves to one is not run again.
    """
    out: list[tuple[Path, object]] = []
    done: set[str] = set()
    for base in list(spec.get("bases") or []) + [b for sw in spec.get("sweeps") or [] for b in sw.get("bases") or []]:
        path = Path(base["config"])
        if str(path) in done:
            continue
        done.add(str(path))
        with open(path, "r", encoding="utf-8") as fh:
            out.append((path, build_config(yaml.safe_load(fh) or {})))
    return out


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    with open(args.sweeps, "r", encoding="utf-8") as fh:
        spec = yaml.safe_load(fh) or {}
    out_dir = Path(args.output_dir or spec.get("output_dir") or "configs/generated")
    commands_path = Path(args.commands or spec.get("commands_file") or out_dir / "commands.sh")
    backend_args = [str(a) for a in spec.get("backend_args") or []]
    default_bases = spec.get("bases") or []
    seeds_override = spec.get("seeds")  # release seeds of every new run (seeds are not hashed)
    if seeds_override is not None and (not isinstance(seeds_override, list) or not seeds_override):
        raise SystemExit(f"seeds must be a non-empty list of integers, got {seeds_override!r}")

    # run name (incl. the config hash) -> (first config, mechanisms done, is a base run of run_all.sh)
    seen: dict[str, tuple[Path, set[str], bool]] = {}
    for base_path, base_cfg in base_configs(spec):
        seen.setdefault(base_cfg.run_name(), (base_path, set(base_cfg.mechanisms), True))
    lines = [
        "#!/usr/bin/env bash",
        f"# Generated by scripts/sweeps.py from {args.sweeps}. Run from the repository root.",
        "# Needs the data artifacts of every base (run_all.sh). Order: 05, 06, 07, 08, 10, 11 per config, then 09.",
        "set -euo pipefail",
        "if [ -f pipeline.env ]; then source pipeline.env; fi",
        "",
    ]
    output_dirs: set[str] = set()
    n_written = 0
    for sweep in spec.get("sweeps") or []:
        unknown = set(sweep) - ALLOWED_SWEEP_KEYS
        if unknown:
            raise SystemExit(f"sweep {sweep.get('name')!r}: unknown keys {sorted(unknown)}")
        name = sweep["name"]
        tiers_mode = sweep.get("tiers")
        if tiers_mode is not None and tiers_mode not in TIERS_VALUES:
            raise SystemExit(f"sweep {name!r}: tiers must be one of {list(TIERS_VALUES)}, got {tiers_mode!r}")
        for base in sweep.get("bases") or default_bases:
            base_path = Path(base["config"])
            with open(base_path, "r", encoding="utf-8") as fh:
                base_raw = yaml.safe_load(fh) or {}
            scheme = base["scheme"]
            for cell_tag, raw in cells(sweep, base_raw):
                key = build_config(raw).run_name()  # seeds are not hashed
                is_base = key in seen and seen[key][2]
                if seeds_override is not None and not is_base:
                    raw["seeds"] = list(seeds_override)  # a run of a base keeps the base seeds
                cfg = build_config(raw)
                path = out_dir / f"{base_path.stem}__{name}__{cell_tag}.yaml"
                only = None
                if key in seen:
                    first, done, _ = seen[key]
                    new = [m for m in cfg.mechanisms if m not in done]
                    if not new:
                        what = "the base run " + first.name + " (run_all.sh)" if is_base else first.name
                        lines.append(f"# {path.name}: same config as {what}, skipped")
                        continue
                    only = new
                    done.update(new)
                else:
                    seen[key] = (path, set(cfg.mechanisms), False)
                path.parent.mkdir(parents=True, exist_ok=True)
                cfg.save(path)
                n_written += 1
                output_dirs.add(cfg.paths.output_dir)
                if only is None:
                    lines.append(f"# {name} / {base_path.stem} / {cell_tag} -> {cfg.output_path()}")
                else:
                    lines.append(f"# {name} / {base_path.stem} / {cell_tag} -> {cfg.output_path()} "
                                 f"(same run as {seen[key][0].name}; adds {' '.join(only)})")
                lines.extend(cell_lines(cfg, path, scheme, backend_args, only, first_tier_only=tiers_mode == "first"))
                lines.append("")
    for od in sorted(output_dirs):
        for csv_name, combined in ANALYSIS_SUMMARIES:
            lines.append(" ".join(["python", "scripts/09_aggregate.py", shlex.quote(f"{od}/*"),
                                   "--csv-name", csv_name, "--output", shlex.quote(f"{od}/{combined}")]))
        lines.append(" ".join(["python", "scripts/09_aggregate.py", shlex.quote(f"{od}/*"),
                               "--output", shlex.quote(f"{od}/sweep_metrics.csv")]))
    write_text_atomic(commands_path, "\n".join(lines) + "\n")
    commands_path.chmod(0o755)
    logger.info("Wrote %d configs to %s and the command list %s", n_written, out_dir, commands_path)


if __name__ == "__main__":
    main()
