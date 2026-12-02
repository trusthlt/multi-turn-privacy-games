# Experiment configuration: YAML to typed dataclasses, with defaults, validation and command-line overrides.
from __future__ import annotations

import argparse
import copy
import dataclasses
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from privseq.io import canonical_json, sha256_hex, write_text_atomic

DOMAINS = ("medqa", "casehold")
SCORING_MODES = ("oracle", "public_reference")
EPS_SPLIT_MODES = ("uniform", "allocated")
PRIOR_KINDS = ("uniform", "explicit", "dirichlet")
# Mechanism names (the main mechanisms plus extra baselines and ablations);
# privseq.mechanisms.sequential.ALL_MECHANISMS has the same set.
DEFAULT_MECHANISMS = (
    "ours", "uniform_split", "dp_only", "distortion_only", "eps0_generic", "utility_only", "raw", "local_only",
)
MECHANISMS = DEFAULT_MECHANISMS + (
    "uniform_random", "nop_uniform_split", "nop_optimized",  # LP code path
    "redaction", "paraphrase",                                # heuristic baselines (no LP, formal = False)
)
# Adversary names of the config `adversaries` list: bayes = formal posterior (always
# computed), text = LLM text adversary (models.text_adversary tiers), nli = zero-shot NLI.
ADVERSARIES = ("bayes", "text", "nli")
DEFAULT_TEXT_ADVERSARY = "meta-llama/Llama-3.2-3B-Instruct"

# Fields that do not change the results of a run and therefore do not enter the
# output-directory hash. Seeds and mechanisms are excluded so that adding seeds or
# mechanisms to an existing run reuses its directory (each gets its own sub-directory).
HASH_EXCLUDED_FIELDS = ("paths", "seeds", "mechanisms")
# Optional top-level fields added later: hashed only when set (not None).
HASH_OMIT_WHEN_NULL = ("d_m_ceiling_fraction",)
# The same for optional fields inside a section: (section, field) pairs.
HASH_OMIT_WHEN_NULL_NESTED = (("lp", "cost_tol"),)

# Tie tolerance of the budget allocation when lp.cost_tol is null.
# privseq.lp.allocation.DEFAULT_COST_TOL has the same value (a test checks it).
DEFAULT_COST_TOL = 1e-6

# Tolerance for "the explicit prior sums to one".
PRIOR_SUM_TOL = 1e-6


class ConfigError(ValueError):
    """Raised when a config file or override is invalid."""


@dataclass
class PriorConfig:
    """Prior over the K secret categories.

    kind: 'uniform', 'explicit' (weights is a list of K floats summing to 1) or
        'dirichlet' (alpha is a positive float or a list of K positive floats).
    """

    kind: str = "uniform"
    weights: list[float] | None = None
    alpha: float | list[float] | None = None


@dataclass
class ModelsConfig:
    """Model identifiers (Hugging Face ids or local paths). None means not set."""

    generator: str | None = None
    integrator: str | None = None
    external: str | None = None
    labelers: list[str] = field(default_factory=list)
    embedder: str | None = None
    # One model id or a list of ids (text-adversary tiers). Kept as written so that
    # existing single-model configs keep their hash; read it via text_adversary_models().
    text_adversary: str | list[str] | None = None
    judge: str | None = None  # oracle judge; None means use `generator`

    def text_adversary_models(self) -> list[str]:
        """The text-adversary tiers in config order; [DEFAULT_TEXT_ADVERSARY] when unset."""
        if self.text_adversary is None:
            return [DEFAULT_TEXT_ADVERSARY]
        if isinstance(self.text_adversary, str):
            return [self.text_adversary]
        return list(self.text_adversary)


@dataclass
class PathsConfig:
    """Where raw data, caches and run outputs live."""

    data_dir: str = "data"
    cache_dir: str = "cache"
    output_dir: str = "outputs"


@dataclass
class SessionsConfig:
    """Session construction (Appendix C.1).

    per_category: sessions per category (N_sessions_per_category).
    calibration_tuples: tuples 0..calibration_tuples-1 are calibration, the rest evaluation.
    seed: sampling seed for the session items.
    splits: only use prefiltered items whose meta.split is listed; empty = all splits.
    label_field: item meta field holding the category ('category', or
        'parent_category' to use the parents of a hierarchical scheme).
    """

    per_category: int = 60
    calibration_tuples: int = 12
    seed: int = 0
    splits: list[str] = field(default_factory=list)
    label_field: str = "category"


@dataclass
class PoolBuildConfig:
    """Public pool construction (Appendix C.2).

    seeds_per_category: None means 200 // K (40 for K = 5, 20 for K = 10).
    seed_splits: labeled items usable as seeds (and as reference items).
    generic_fraction: rewrites with seed cosine in this lowest fraction are tagged generic.
    """

    seeds_per_category: int | None = None
    seed_splits: list[str] = field(default_factory=lambda: ["train"])
    generator_temperature: float = 0.7
    generator_max_tokens: int = 1024
    distant_calls: int = 10
    distant_temperature: float = 0.9
    filler_file: str = "configs/filler.txt"
    casehold_seed_words: int = 60
    max_chars: int = 400
    min_length_ratio: float = 0.3
    max_length_ratio: float = 3.0
    intent_min_cos: float = 0.30
    leak_max_cos: float = 0.95
    leak_ngram: int = 8
    generic_fraction: float = 1.0 / 3.0
    subset_sizes: list[int] = field(default_factory=lambda: [500, 1000])
    seed: int = 0


@dataclass
class AssemblyConfig:
    """Per-turn candidate assembly (Appendix C.2). The rng of turn t of a
    session is seeded by (seed, session_id, t)."""

    seed: int = 0


@dataclass
class CostConfig:
    """Cost tables (Appendix C.2).

    sim_weight: oracle blend weight w (0 = the paper's definition).
    reference_per_category: R reference items per category (public_reference mode).
    reference_seed: sampling seed for the reference items.
    judge_shortcut_cos: oracle embedding shortcut: a (candidate,
        paired item) pair whose cosine between the cached answer and "stem + gold
        option text" is below this value gets Q = 0 without a judge call. -1 disables it.
    """

    sim_weight: float = 0.0
    reference_per_category: int = 20
    reference_seed: int = 0
    judge_shortcut_cos: float = 0.30


@dataclass
class LPConfig:
    """LP mechanism and budget allocation (paper Sections 4.3 and 5.3).

    stop_max_posterior: stop a session before solving when max posterior exceeds
        this value; None (default) disables the rule.
    allocate_floors: also allocate per-turn floors (exhaustive search, tiny grids only).
    eps_grid_step: step of the per-turn eps grid and of the allocation DP state.
    delta: target on the final Bayes error; None means the uniform split's bound.
    cost_tol: predicted costs within this tolerance count as equal in the allocation
        (tie rule); None means the allocation default DEFAULT_COST_TOL (1e-6). In YAML
        write it with a dot, e.g. 1.0e-6 or 0.000001 (a plain 1e-6 is read as a string).
    """

    stop_max_posterior: float | None = None
    allocate_floors: bool = False
    eps_grid_step: float = 0.1
    delta: float | None = None
    cost_tol: float | None = None

    def effective_cost_tol(self) -> float:
        """cost_tol when set, else DEFAULT_COST_TOL."""
        return DEFAULT_COST_TOL if self.cost_tol is None else float(self.cost_tol)


@dataclass
class Config:
    """Top-level experiment configuration."""

    domain: str
    scoring_mode: str
    K: int = 5
    T: int = 5
    M: int = 100
    pool_size: int = 2000
    prior: PriorConfig = field(default_factory=PriorConfig)
    eps_total: float = 2.5
    eps_split: str = "uniform"
    d_m: float = 0.58
    # When set, 05_run_mechanisms.py replaces d_m by floor(f * ceiling * 100) / 100, where
    # ceiling = distortion_risk(prior, semantic distance) is the largest feasible turn-1 floor.
    d_m_ceiling_fraction: float | None = None
    adversaries: list[str] = field(default_factory=list)
    mechanisms: list[str] = field(default_factory=lambda: list(DEFAULT_MECHANISMS))
    seeds: list[int] = field(default_factory=lambda: [0])
    models: ModelsConfig = field(default_factory=ModelsConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    sessions: SessionsConfig = field(default_factory=SessionsConfig)
    pool: PoolBuildConfig = field(default_factory=PoolBuildConfig)
    assembly: AssemblyConfig = field(default_factory=AssemblyConfig)
    cost: CostConfig = field(default_factory=CostConfig)
    lp: LPConfig = field(default_factory=LPConfig)

    # ------------------------------------------------------------------ helpers

    def to_dict(self) -> dict[str, Any]:
        """Return the config as plain nested dicts/lists."""
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> None:
        """Write the resolved config as YAML (useful to store next to outputs)."""
        write_text_atomic(path, yaml.safe_dump(self.to_dict(), sort_keys=False))

    def config_hash(self, length: int = 10) -> str:
        """Hash of every field except those in HASH_EXCLUDED_FIELDS.

        Optional fields in HASH_OMIT_WHEN_NULL (top level) and HASH_OMIT_WHEN_NULL_NESTED
        (inside a section, e.g. lp.cost_tol) are left out while they are None, so configs
        that do not set them keep the hash they had before the field existed.
        """
        relevant = {
            k: v for k, v in self.to_dict().items()
            if k not in HASH_EXCLUDED_FIELDS and not (k in HASH_OMIT_WHEN_NULL and v is None)
        }
        for section, name in HASH_OMIT_WHEN_NULL_NESTED:
            if section in relevant and name in relevant[section] and relevant[section][name] is None:
                relevant[section] = {k: v for k, v in relevant[section].items() if k != name}
        return sha256_hex(canonical_json(relevant))[:length]

    def run_name(self) -> str:
        """Human-readable prefix plus config hash, e.g. 'medqa_K5_T5_eps2.5_oracle_1a2b3c4d5e'."""
        prefix = f"{self.domain}_K{self.K}_T{self.T}_eps{self.eps_total:g}_{self.scoring_mode}"
        return f"{prefix}_{self.config_hash()}"

    def output_path(self) -> Path:
        """Deterministic run directory: <paths.output_dir>/<run_name()>."""
        return Path(self.paths.output_dir) / self.run_name()

    def seed_output_path(self, seed: int) -> Path:
        """Per-seed sub-directory of the run directory."""
        return self.output_path() / f"seed_{seed}"

    def per_turn_eps(self) -> list[float]:
        """Per-turn privacy budgets for the 'uniform' split (eps_total / T each turn).

        The 'allocated' split is not computed here: the per-turn budgets of the LP
        mechanisms come from privseq.lp.allocation.allocate_budgets and
        privseq.mechanisms.sequential.mechanism_budgets. So it raises
        NotImplementedError here.
        """
        if self.eps_split == "uniform":
            return [self.eps_total / self.T] * self.T
        raise NotImplementedError(
            "eps_split='allocated' is computed by privseq.lp.allocation, not by Config.per_turn_eps()."
        )


# ---------------------------------------------------------------------- parsing


def _check_keys(raw: dict, allowed: set[str], where: str) -> None:
    unknown = set(raw) - allowed
    if unknown:
        raise ConfigError(f"Unknown key(s) in {where}: {sorted(unknown)}. Allowed: {sorted(allowed)}")


def _field_names(cls: type) -> set[str]:
    return {f.name for f in dataclasses.fields(cls)}


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{name} must be an integer, got {value!r}")
    return value


def _as_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ConfigError(f"{name} must be finite, got {value!r}")
    return value


def _as_optional_str(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{name} must be a non-empty string or null, got {value!r}")
    return value


def _as_str_list(value: Any, name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise ConfigError(f"{name} must be a list of non-empty strings, got {value!r}")
    return list(value)


def _normalize_prior_raw(raw: Any) -> dict:
    """Accept the short YAML forms of the prior and return the dict form.

    'uniform' -> {kind: uniform}; [p1..pK] -> {kind: explicit, weights: [...]};
    a dict is returned unchanged (copied).
    """
    if raw is None:
        return {"kind": "uniform"}
    if isinstance(raw, str):
        return {"kind": raw}
    if isinstance(raw, list):
        return {"kind": "explicit", "weights": raw}
    if isinstance(raw, dict):
        return dict(raw)
    raise ConfigError(f"prior must be a string, a list of floats or a mapping, got {raw!r}")


def _build_prior(raw: dict, K: int) -> PriorConfig:
    _check_keys(raw, _field_names(PriorConfig), "prior")
    kind = raw.get("kind", "uniform")
    if kind not in PRIOR_KINDS:
        raise ConfigError(f"prior.kind must be one of {PRIOR_KINDS}, got {kind!r}")
    weights = raw.get("weights")
    alpha = raw.get("alpha")

    if kind == "uniform":
        if weights is not None or alpha is not None:
            raise ConfigError("prior.kind=uniform takes no weights or alpha")
        return PriorConfig(kind="uniform")

    if kind == "explicit":
        if alpha is not None:
            raise ConfigError("prior.kind=explicit takes weights, not alpha")
        if not isinstance(weights, list) or len(weights) != K:
            raise ConfigError(f"prior.weights must be a list of K={K} floats, got {weights!r}")
        w = [_as_float(x, "prior.weights[i]") for x in weights]
        if any(x < 0 for x in w):
            raise ConfigError(f"prior.weights must be non-negative, got {w}")
        if abs(sum(w) - 1.0) > PRIOR_SUM_TOL:
            raise ConfigError(f"prior.weights must sum to 1, got sum={sum(w)}")
        return PriorConfig(kind="explicit", weights=w)

    # dirichlet
    if weights is not None:
        raise ConfigError("prior.kind=dirichlet takes alpha, not weights")
    if alpha is None:
        raise ConfigError("prior.kind=dirichlet needs alpha (a float or a list of K floats)")
    if isinstance(alpha, list):
        if len(alpha) != K:
            raise ConfigError(f"prior.alpha list must have K={K} entries, got {len(alpha)}")
        a: float | list[float] = [_as_float(x, "prior.alpha[i]") for x in alpha]
        if any(x <= 0 for x in a):
            raise ConfigError(f"prior.alpha entries must be > 0, got {a}")
    else:
        a = _as_float(alpha, "prior.alpha")
        if a <= 0:
            raise ConfigError(f"prior.alpha must be > 0, got {a}")
    return PriorConfig(kind="dirichlet", alpha=a)


def _as_text_adversary(value: Any) -> str | list[str] | None:
    """models.text_adversary: null, one model id, or a non-empty list of distinct ids with distinct short names."""
    if value is None or isinstance(value, str):
        return _as_optional_str(value, "models.text_adversary")
    models = _as_str_list(value, "models.text_adversary")
    if not models:
        raise ConfigError("models.text_adversary must be a model id or a non-empty list of model ids")
    shorts = [model_short_name(m) for m in models]
    if len(set(shorts)) != len(shorts):
        raise ConfigError(f"models.text_adversary tiers must have distinct short names, got {shorts}")
    return models


def model_short_name(model: str) -> str:
    """Short tier name of a model id: last path part, lower case, '-instruct' dropped, other characters '-'.

    'meta-llama/Llama-3.2-3B-Instruct' -> 'llama-3.2-3b'.
    """
    name = model.rstrip("/").split("/")[-1].lower()
    name = re.sub(r"[-_]instruct$", "", name)
    return re.sub(r"[^a-z0-9.]+", "-", name).strip("-") or "model"


def _build_models(raw: dict) -> ModelsConfig:
    _check_keys(raw, _field_names(ModelsConfig), "models")
    labelers = _as_str_list(raw.get("labelers"), "models.labelers")
    if labelers and len(set(labelers)) != len(labelers):
        raise ConfigError(f"models.labelers must be distinct models, got {labelers}")
    return ModelsConfig(
        generator=_as_optional_str(raw.get("generator"), "models.generator"),
        integrator=_as_optional_str(raw.get("integrator"), "models.integrator"),
        external=_as_optional_str(raw.get("external"), "models.external"),
        labelers=labelers,
        embedder=_as_optional_str(raw.get("embedder"), "models.embedder"),
        text_adversary=_as_text_adversary(raw.get("text_adversary")),
        judge=_as_optional_str(raw.get("judge"), "models.judge"),
    )


def _build_paths(raw: dict) -> PathsConfig:
    _check_keys(raw, _field_names(PathsConfig), "paths")
    defaults = PathsConfig()
    values = {}
    for name in ("data_dir", "cache_dir", "output_dir"):
        value = raw.get(name, getattr(defaults, name))
        if not isinstance(value, str) or not value:
            raise ConfigError(f"paths.{name} must be a non-empty string, got {value!r}")
        values[name] = value
    return PathsConfig(**values)


def _build_simple_section(cls: type, raw: dict, where: str) -> Any:
    """Build a flat dataclass section whose fields are int, float, str, bool or lists.

    The expected type of each field is taken from its default value; a default
    of None (only PoolBuildConfig.seeds_per_category) accepts None or an int.
    """
    _check_keys(raw, _field_names(cls), where)
    defaults = cls()
    values: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        name = f"{where}.{f.name}"
        default = getattr(defaults, f.name)
        if f.name not in raw:
            values[f.name] = default
            continue
        value = raw[f.name]
        if default is None:
            values[f.name] = None if value is None else _as_int(value, name)
        elif isinstance(default, bool):
            if not isinstance(value, bool):
                raise ConfigError(f"{name} must be true or false, got {value!r}")
            values[f.name] = value
        elif isinstance(default, int):
            values[f.name] = _as_int(value, name)
        elif isinstance(default, float):
            values[f.name] = _as_float(value, name)
        elif isinstance(default, str):
            if not isinstance(value, str) or not value:
                raise ConfigError(f"{name} must be a non-empty string, got {value!r}")
            values[f.name] = value
        elif isinstance(default, list):
            if value is None:
                value = []
            if not isinstance(value, list):
                raise ConfigError(f"{name} must be a list, got {value!r}")
            values[f.name] = list(value)
        else:  # pragma: no cover - only the types above are used
            values[f.name] = value
    return cls(**values)


def _build_lp_section(raw: dict) -> LPConfig:
    _check_keys(raw, _field_names(LPConfig), "lp")
    defaults = LPConfig()
    stop = raw.get("stop_max_posterior", defaults.stop_max_posterior)
    if stop is not None:
        stop = _as_float(stop, "lp.stop_max_posterior")
        if not 0.0 < stop <= 1.0:
            raise ConfigError(f"lp.stop_max_posterior must be in (0, 1] or null, got {stop}")
    allocate_floors = raw.get("allocate_floors", defaults.allocate_floors)
    if not isinstance(allocate_floors, bool):
        raise ConfigError(f"lp.allocate_floors must be true or false, got {allocate_floors!r}")
    step = _as_float(raw.get("eps_grid_step", defaults.eps_grid_step), "lp.eps_grid_step")
    if step <= 0:
        raise ConfigError(f"lp.eps_grid_step must be > 0, got {step}")
    delta = raw.get("delta", defaults.delta)
    if delta is not None:
        delta = _as_float(delta, "lp.delta")
        if not 0.0 <= delta <= 1.0:
            raise ConfigError(f"lp.delta must be in [0, 1] or null, got {delta}")
    cost_tol = raw.get("cost_tol", defaults.cost_tol)
    if cost_tol is not None:
        cost_tol = _as_float(cost_tol, "lp.cost_tol")
        if cost_tol < 0:
            raise ConfigError(f"lp.cost_tol must be >= 0 or null, got {cost_tol}")
    return LPConfig(stop_max_posterior=stop, allocate_floors=allocate_floors, eps_grid_step=step, delta=delta,
                    cost_tol=cost_tol)


def _validate_pipeline_sections(
    sessions: SessionsConfig, pool: PoolBuildConfig, cost: CostConfig
) -> None:
    if sessions.per_category < 1:
        raise ConfigError(f"sessions.per_category must be >= 1, got {sessions.per_category}")
    if not 0 <= sessions.calibration_tuples < sessions.per_category:
        raise ConfigError(
            "sessions.calibration_tuples must be in [0, sessions.per_category), got "
            f"{sessions.calibration_tuples} with per_category={sessions.per_category}"
        )
    if sessions.label_field not in ("category", "parent_category"):
        raise ConfigError(f"sessions.label_field must be 'category' or 'parent_category', got {sessions.label_field!r}")
    if pool.seeds_per_category is not None and pool.seeds_per_category < 1:
        raise ConfigError(f"pool.seeds_per_category must be >= 1 or null, got {pool.seeds_per_category}")
    if not 0 < pool.min_length_ratio <= pool.max_length_ratio:
        raise ConfigError("pool.min_length_ratio must be > 0 and <= pool.max_length_ratio")
    if not 0.0 <= pool.generic_fraction <= 1.0:
        raise ConfigError(f"pool.generic_fraction must be in [0, 1], got {pool.generic_fraction}")
    if pool.leak_ngram < 1 or pool.max_chars < 1 or pool.distant_calls < 0:
        raise ConfigError("pool.leak_ngram and pool.max_chars must be >= 1, pool.distant_calls >= 0")
    if any(isinstance(s, bool) or not isinstance(s, int) or s < 1 for s in pool.subset_sizes):
        raise ConfigError(f"pool.subset_sizes must be positive integers, got {pool.subset_sizes}")
    if not 0.0 <= cost.sim_weight <= 1.0:
        raise ConfigError(f"cost.sim_weight must be in [0, 1], got {cost.sim_weight}")
    if cost.reference_per_category < 1:
        raise ConfigError(f"cost.reference_per_category must be >= 1, got {cost.reference_per_category}")
    if not -1.0 <= cost.judge_shortcut_cos <= 1.0:
        raise ConfigError(f"cost.judge_shortcut_cos must be in [-1, 1], got {cost.judge_shortcut_cos}")


def build_config(raw: dict) -> Config:
    """Validate a raw nested dict (as loaded from YAML) and build a Config."""
    if not isinstance(raw, dict):
        raise ConfigError(f"Config root must be a mapping, got {type(raw).__name__}")
    _check_keys(raw, _field_names(Config), "config")
    defaults = Config(domain="medqa", scoring_mode="oracle")  # only used for default values

    for required in ("domain", "scoring_mode"):
        if required not in raw:
            raise ConfigError(f"Missing required key: {required}")

    domain = raw["domain"]
    if domain not in DOMAINS:
        raise ConfigError(f"domain must be one of {DOMAINS}, got {domain!r}")
    scoring_mode = raw["scoring_mode"]
    if scoring_mode not in SCORING_MODES:
        raise ConfigError(f"scoring_mode must be one of {SCORING_MODES}, got {scoring_mode!r}")

    K = _as_int(raw.get("K", defaults.K), "K")
    T = _as_int(raw.get("T", defaults.T), "T")
    M = _as_int(raw.get("M", defaults.M), "M")
    pool_size = _as_int(raw.get("pool_size", defaults.pool_size), "pool_size")
    if K < 2:
        raise ConfigError(f"K must be >= 2, got {K}")
    for name, value in (("T", T), ("M", M), ("pool_size", pool_size)):
        if value < 1:
            raise ConfigError(f"{name} must be >= 1, got {value}")

    eps_total = _as_float(raw.get("eps_total", defaults.eps_total), "eps_total")
    if eps_total <= 0:
        raise ConfigError(f"eps_total must be > 0, got {eps_total}")
    eps_split = raw.get("eps_split", defaults.eps_split)
    if eps_split not in EPS_SPLIT_MODES:
        raise ConfigError(f"eps_split must be one of {EPS_SPLIT_MODES}, got {eps_split!r}")

    d_m = _as_float(raw.get("d_m", defaults.d_m), "d_m")
    if d_m < 0:
        raise ConfigError(f"d_m must be >= 0, got {d_m}")
    d_m_fraction = raw.get("d_m_ceiling_fraction")
    if d_m_fraction is not None:
        d_m_fraction = _as_float(d_m_fraction, "d_m_ceiling_fraction")
        if not 0.0 < d_m_fraction <= 1.0:
            raise ConfigError(f"d_m_ceiling_fraction must be in (0, 1] or null, got {d_m_fraction}")

    adversaries = _as_str_list(raw.get("adversaries", []), "adversaries")
    unknown_adv = [a for a in adversaries if a not in ADVERSARIES]
    if unknown_adv:
        raise ConfigError(f"Unknown adversary(ies) {unknown_adv}; choose from {list(ADVERSARIES)}")

    mechanisms = _as_str_list(raw.get("mechanisms", list(DEFAULT_MECHANISMS)), "mechanisms")
    if not mechanisms:
        raise ConfigError("mechanisms must be a non-empty list")
    unknown_mechs = [m for m in mechanisms if m not in MECHANISMS]
    if unknown_mechs:
        raise ConfigError(f"Unknown mechanism(s) {unknown_mechs}; choose from {list(MECHANISMS)}")
    if len(set(mechanisms)) != len(mechanisms):
        raise ConfigError(f"mechanisms must be distinct, got {mechanisms}")

    seeds_raw = raw.get("seeds", defaults.seeds)
    if not isinstance(seeds_raw, list) or not seeds_raw:
        raise ConfigError(f"seeds must be a non-empty list of integers, got {seeds_raw!r}")
    seeds = [_as_int(s, "seeds[i]") for s in seeds_raw]
    if len(set(seeds)) != len(seeds):
        raise ConfigError(f"seeds must be distinct, got {seeds}")

    def section(name: str) -> dict:
        value = raw.get(name) or {}
        if not isinstance(value, dict):
            raise ConfigError(f"{name} must be a mapping, got {value!r}")
        return value

    sessions = _build_simple_section(SessionsConfig, section("sessions"), "sessions")
    pool = _build_simple_section(PoolBuildConfig, section("pool"), "pool")
    assembly = _build_simple_section(AssemblyConfig, section("assembly"), "assembly")
    cost = _build_simple_section(CostConfig, section("cost"), "cost")
    _validate_pipeline_sections(sessions, pool, cost)

    return Config(
        domain=domain,
        scoring_mode=scoring_mode,
        K=K,
        T=T,
        M=M,
        pool_size=pool_size,
        prior=_build_prior(_normalize_prior_raw(raw.get("prior")), K),
        eps_total=eps_total,
        eps_split=eps_split,
        d_m=d_m,
        d_m_ceiling_fraction=d_m_fraction,
        adversaries=adversaries,
        mechanisms=mechanisms,
        seeds=seeds,
        models=_build_models(section("models")),
        paths=_build_paths(section("paths")),
        sessions=sessions,
        pool=pool,
        assembly=assembly,
        cost=cost,
        lp=_build_lp_section(section("lp")),
    )


# -------------------------------------------------------------------- overrides


def parse_override_value(text: str) -> Any:
    """Parse the right-hand side of an override as YAML.

    PyYAML reads '1e-3' as a string, so numeric-looking strings are converted
    to int/float afterwards.
    """
    value = yaml.safe_load(text) if text.strip() else ""
    if isinstance(value, str):
        for cast in (int, float):
            try:
                return cast(value)
            except ValueError:
                pass
    return value


def apply_overrides(raw: dict, overrides: list[str]) -> dict:
    """Return a copy of `raw` with dotted-key overrides applied.

    Each override looks like 'key.sub=value'. Intermediate mappings are created
    when missing. The prior is first expanded to its mapping form so that
    'prior.kind=...' works even when the YAML used the short form.
    """
    out = copy.deepcopy(raw)
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"Override must look like key.sub=value, got {item!r}")
        key, value_text = item.split("=", 1)
        parts = [p for p in key.strip().split(".") if p]
        if not parts:
            raise ConfigError(f"Empty key in override {item!r}")
        value = parse_override_value(value_text)
        if parts[0] == "prior" and len(parts) > 1:
            out["prior"] = _normalize_prior_raw(out.get("prior"))
        node = out
        for part in parts[:-1]:
            child = node.get(part)
            if child is None:
                child = {}
                node[part] = child
            if not isinstance(child, dict):
                raise ConfigError(f"Cannot set {key!r}: {part!r} is not a mapping")
            node = child
        node[parts[-1]] = value
    return out


# ------------------------------------------------------------------ entry points


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Load a YAML file (optional), apply overrides, validate, return a Config."""
    raw: dict = {}
    if path is not None:
        with open(path, "r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, dict):
            raise ConfigError(f"{path}: config root must be a mapping")
        raw = loaded
    raw = apply_overrides(raw, overrides or [])
    return build_config(raw)


def add_config_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the standard --config and --set arguments to a script's parser."""
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML experiment config (see privseq/config.py for the layout).",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY.SUB=VALUE",
        help="Override one config value, e.g. --set eps_total=1.0 --set models.embedder=foo. "
        "The value is parsed as YAML. Can be repeated.",
    )


def config_from_args(args: argparse.Namespace) -> Config:
    """Build a Config from parsed --config/--set arguments."""
    return load_config(args.config, args.overrides)
