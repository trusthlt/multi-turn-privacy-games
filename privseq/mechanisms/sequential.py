# Sequential mechanism runner (paper Section 4.3, Algorithm 1).
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Hashable, Mapping, Sequence

import numpy as np

from privseq.io import safe_name, write_text_atomic
from privseq.lp.perturn import STATUS_INFEASIBLE, STATUS_OPTIMAL, PerTurnResult, distortion_risk, solve_perturn_lp
from privseq.lp.posterior import POSTERIOR_FLOOR, bayes_update

logger = logging.getLogger(__name__)

PoolId = Hashable
Assembler = Callable[[int, list[str], np.random.Generator], list[PoolId]]
CostBuilder = Callable[[list[PoolId], Any, int], np.ndarray]

LP_MECHANISMS = (
    "ours", "uniform_split", "dp_only", "distortion_only", "eps0_generic", "utility_only",
    "uniform_random", "nop_uniform_split", "nop_optimized",
)
PASSTHROUGH_MECHANISMS = ("raw", "local_only", "redaction", "paraphrase")
ALL_MECHANISMS = LP_MECHANISMS + PASSTHROUGH_MECHANISMS
# Passthrough mechanisms whose released text is not the private item, so their
# external answer comes from scripts/05b_external_answers.py (not the prefilter).
TEXT_ANSWER_MECHANISMS = ("redaction", "paraphrase")
# No-posterior ablation: the LP solves at pi_1 at every turn.
FREEZE_PRIOR_MECHANISMS = ("nop_uniform_split", "nop_optimized")

STOP_INFEASIBLE = "infeasible"
STOP_SOLVER = "solver_status"
STOP_MAX_POSTERIOR = "max_posterior"

# Tolerance used when checking that cost tables lie in [0, 1].
COST_RANGE_TOL = 1e-9


# ------------------------------------------------------------------------ seeds


def _seed_part(value: Any) -> int:
    """Map an int or any other value (e.g. a string session id) to a 64-bit int."""
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value >= 0:
        return int(value)
    digest = hashlib.sha256(str(value).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def make_rng(*parts: Any) -> np.random.Generator:
    """Deterministic Generator from a tuple of seed parts (ints or strings)."""
    return np.random.default_rng(np.random.SeedSequence([_seed_part(p) for p in parts]))


# ---------------------------------------------------------------------- budgets


@dataclass(frozen=True)
class TurnBudget:
    """Per-turn budget. eps = math.inf disables DP, d_m = 0 disables the floor."""

    eps: float
    d_m: float


def mechanism_budgets(
    mechanism: str,
    T: int,
    eps_total: float,
    d_m: float,
    allocation: Any | None = None,
) -> list[TurnBudget]:
    """Budget presets for the LP mechanisms.

    - ours: the allocated (eps_t, d_m_t) from `allocation.ours` (required).
    - uniform_split: eps_T / T per turn; floor from `allocation.uniform` if given,
      else the configured d_m.
    - dp_only: eps_T / T per turn, d_m = 0.
    - distortion_only: eps = inf, d_m per turn = d_m.
    - eps0_generic: eps = 0, d_m = 0.
    - utility_only: eps = inf, d_m = 0.
    - uniform_random: eps = 0, d_m = 0 (the table is uniform, see `uniform_table_solver`).
    - nop_uniform_split: the uniform_split budgets; nop_optimized: the `ours` budgets
      (both run with `freeze_prior=True`, see `mechanism_run_options`).

    Args:
        allocation: an `AllocationResult` (or anything with `.ours` / `.uniform`
            carrying `.eps` and `.d_m` lists).
    """
    if mechanism not in LP_MECHANISMS:
        raise ValueError(f"{mechanism!r} is not an LP mechanism; choose from {LP_MECHANISMS}")
    if mechanism == "nop_optimized":
        return mechanism_budgets("ours", T, eps_total, d_m, allocation)
    if mechanism == "nop_uniform_split":
        return mechanism_budgets("uniform_split", T, eps_total, d_m, allocation)
    if mechanism == "uniform_random":
        return [TurnBudget(0.0, 0.0)] * T
    if mechanism == "ours":
        if allocation is None:
            raise ValueError("mechanism 'ours' needs an allocation result")
        sched = allocation.ours
        if len(sched.eps) != T:
            raise ValueError(f"allocation has {len(sched.eps)} turns, expected T={T}")
        return [TurnBudget(float(e), float(f)) for e, f in zip(sched.eps, sched.d_m)]
    eps_u = eps_total / T
    if mechanism == "uniform_split":
        if allocation is not None:
            sched = allocation.uniform
            return [TurnBudget(float(e), float(f)) for e, f in zip(sched.eps, sched.d_m)]
        return [TurnBudget(eps_u, d_m)] * T
    if mechanism == "dp_only":
        return [TurnBudget(eps_u, 0.0)] * T
    if mechanism == "distortion_only":
        return [TurnBudget(math.inf, d_m)] * T
    if mechanism == "eps0_generic":
        return [TurnBudget(0.0, 0.0)] * T
    return [TurnBudget(math.inf, 0.0)] * T  # utility_only


Solver = Callable[[np.ndarray, np.ndarray, np.ndarray, float, float], PerTurnResult]


def uniform_table_solver(pi: np.ndarray, cost: np.ndarray, dist: np.ndarray, eps: float, d_m: float) -> PerTurnResult:
    """`uniform_random`: p[s, o] = 1 / M for every row (secret-independent, so eps-DP for every eps >= 0).

    Same return type as `solve_perturn_lp`. Objective = mean over o of sum_s pi[s]
    cost[o, s]; x[o] = risk(pi) / M (the tight distortion slack of identical rows).
    The floor d_m is not enforced (the preset uses d_m = 0); if d_m > risk(pi) the
    result is reported infeasible, like the LP.
    """
    start = time.perf_counter()
    pi = np.asarray(pi, dtype=np.float64)
    cost = np.asarray(cost, dtype=np.float64)
    M, K = cost.shape
    risk = distortion_risk(pi, dist)
    if d_m > 0 and risk < d_m:
        return PerTurnResult(STATUS_INFEASIBLE, None, None, None, time.perf_counter() - start, "risk(pi) < d_m")
    table = np.full((K, M), 1.0 / M)
    objective = float(np.dot(cost.mean(axis=0), pi))
    x = np.full(M, risk / M)
    return PerTurnResult(STATUS_OPTIMAL, table, x, objective, time.perf_counter() - start, "uniform table")


def mechanism_run_options(mechanism: str) -> dict:
    """Extra `run_session` keyword arguments of an LP mechanism: `solver` and `freeze_prior`."""
    if mechanism not in LP_MECHANISMS:
        raise ValueError(f"{mechanism!r} is not an LP mechanism; choose from {LP_MECHANISMS}")
    return {
        "solver": uniform_table_solver if mechanism == "uniform_random" else solve_perturn_lp,
        "freeze_prior": mechanism in FREEZE_PRIOR_MECHANISMS,
    }


# ------------------------------------------------------------------ trajectory


@dataclass
class TurnRecord:
    """What happened at one answered turn.

    For LP mechanisms `table` (K, M) and `cost` (M, K) are set; for passthrough
    mechanisms they are None and `candidate_ids` is empty.
    """

    t: int
    candidate_ids: list
    released_index: int | None
    released_id: Any
    released_text: str | None
    cost_true: float | None
    objective: float | None
    risk: float | None
    eps: float | None
    d_m: float | None
    solve_time_seconds: float | None = None
    assembly_time_seconds: float | None = None
    cost_time_seconds: float | None = None
    sample_time_seconds: float | None = None
    latency_seconds: float | None = None
    table: np.ndarray | None = field(default=None, repr=False)
    cost: np.ndarray | None = field(default=None, repr=False)


@dataclass
class Trajectory:
    """One session's run of one mechanism.

    `posteriors[0]` is the prior and `posteriors[k]` the posterior after the k-th
    answered turn, so `len(posteriors) == len(turns) + 1`. `stop_turn` is the
    1-indexed turn at which the session stopped (not answered), or None.
    `formal` is False for the passthrough mechanisms, whose posterior is not an
    adversary posterior. `freeze_prior` is True when the LP solved at pi_1 at every
    turn (no-posterior ablation); `posteriors` is still the exact adversary posterior.
    """

    session_id: Any
    tuple_id: Any
    true_secret: int
    mechanism: str
    T: int
    prior: list[float]
    budgets: list[TurnBudget]
    posteriors: list[list[float]]
    turns: list[TurnRecord]
    stop_turn: int | None = None
    stop_reason: str | None = None
    release_seed: int | None = None
    assembly_seed: int | None = None
    formal: bool = True
    meta: dict = field(default_factory=dict)
    freeze_prior: bool = False

    @property
    def K(self) -> int:
        return len(self.prior)

    @property
    def final_posterior(self) -> np.ndarray:
        return np.asarray(self.posteriors[-1], dtype=np.float64)

    @property
    def n_answered(self) -> int:
        return len(self.turns)

    @property
    def stopped(self) -> bool:
        return self.stop_turn is not None


# --------------------------------------------------------------------- runner


def run_session(
    *,
    session_id: Any,
    tuple_id: Any,
    true_secret: int,
    prior: Sequence[float],
    dist: np.ndarray,
    budgets: Sequence[TurnBudget],
    assemble: Assembler,
    cost_builder: CostBuilder,
    pool_texts: Mapping[PoolId, str],
    release_seed: int,
    assembly_seed: int = 0,
    mechanism: str = "ours",
    stop_max_posterior: float | None = None,
    posterior_floor: float = POSTERIOR_FLOOR,
    freeze_prior: bool = False,
    solver: Solver | None = None,
) -> Trajectory:
    """Run one session of an LP mechanism (Algorithm 1).

    Args:
        session_id, tuple_id: identifiers; tuple_id is passed to the cost builder.
        true_secret: index of s_i in 0..K-1.
        prior: pi_1 (K,).
        dist: (K, K) distortion matrix used in the LP.
        budgets: one TurnBudget per turn; T = len(budgets).
        assemble: `assemble(t, history_texts, rng) -> list[pool_id]`; receives only
            the texts released so far and an RNG seeded by (assembly_seed, session_id, t).
        cost_builder: `cost_builder(pool_ids, tuple_id, t) -> (M, K)` costs in [0, 1].
        pool_texts: pool_id -> text, used to build the released history.
        release_seed: with session_id seeds the release RNG.
        assembly_seed: seeds the per-turn assembly RNG.
        mechanism: name stored in the trajectory.
        stop_max_posterior: if set, stop before solving when max pi > threshold.
            With freeze_prior the rule looks at the LP prior pi_1 (the mechanism
            does not track the posterior).
        posterior_floor: floor applied in the Bayes update.
        freeze_prior: the LP solves at pi_1 at every turn (no-posterior ablation).
            The recorded posterior (and `risk` of each turn) is still the exact
            adversary posterior, updated by Bayes from the released column.
        solver: replaces `solve_perturn_lp` (same signature and result), e.g.
            `uniform_table_solver`. Default: the per-turn LP.
    """
    pi = np.asarray(prior, dtype=np.float64)
    lp_prior = pi.copy()
    solve = solver or solve_perturn_lp
    K = pi.size
    if not 0 <= true_secret < K:
        raise ValueError(f"true_secret must be in [0, {K}), got {true_secret}")
    dist = np.asarray(dist, dtype=np.float64)
    T = len(budgets)
    release_rng = make_rng(release_seed, session_id)

    posteriors: list[list[float]] = [pi.tolist()]
    turns: list[TurnRecord] = []
    history_texts: list[str] = []
    stop_turn: int | None = None
    stop_reason: str | None = None

    for t in range(1, T + 1):
        budget = budgets[t - 1]
        lp_pi = lp_prior if freeze_prior else pi
        if stop_max_posterior is not None and lp_pi.max() > stop_max_posterior:
            stop_turn, stop_reason = t, STOP_MAX_POSTERIOR
            logger.info("Session %s: stop at turn %d, max posterior %.4f > %.4f",
                        session_id, t, lp_pi.max(), stop_max_posterior)
            break

        turn_start = time.perf_counter()
        candidate_ids = list(assemble(t, list(history_texts), make_rng(assembly_seed, session_id, t)))
        t_assembled = time.perf_counter()
        cost = np.asarray(cost_builder(candidate_ids, tuple_id, t), dtype=np.float64)
        t_costed = time.perf_counter()
        if cost.shape != (len(candidate_ids), K):
            raise ValueError(f"cost_builder returned shape {cost.shape}, expected ({len(candidate_ids)}, {K})")
        if np.any(cost < -COST_RANGE_TOL) or np.any(cost > 1 + COST_RANGE_TOL):
            raise ValueError("cost_builder returned values outside [0, 1]")

        risk = distortion_risk(pi, dist)  # at the adversary posterior (= the LP prior unless frozen)
        res = solve(lp_pi, cost, dist, budget.eps, budget.d_m)
        if res.status != STATUS_OPTIMAL:
            stop_turn = t
            stop_reason = STOP_INFEASIBLE if res.status == "infeasible" else f"{STOP_SOLVER}:{res.status}"
            logger.info("Session %s: stop at turn %d (%s; risk %.4f, d_m %.4f)",
                        session_id, t, stop_reason, distortion_risk(lp_pi, dist), budget.d_m)
            break

        t_sample = time.perf_counter()
        row = res.table[true_secret]
        released = int(release_rng.choice(len(candidate_ids), p=row / row.sum()))
        t_sampled = time.perf_counter()

        released_id = candidate_ids[released]
        released_text = pool_texts[released_id]
        turns.append(
            TurnRecord(
                t=t,
                candidate_ids=candidate_ids,
                released_index=released,
                released_id=released_id,
                released_text=released_text,
                cost_true=float(cost[released, true_secret]),
                objective=float(res.objective),
                risk=risk,
                eps=float(budget.eps),
                d_m=float(budget.d_m),
                solve_time_seconds=res.solve_time_seconds,
                assembly_time_seconds=t_assembled - turn_start,
                cost_time_seconds=t_costed - t_assembled,
                sample_time_seconds=t_sampled - t_sample,
                latency_seconds=t_sampled - turn_start,
                table=res.table,
                cost=cost,
            )
        )
        pi = bayes_update(pi, res.table[:, released], floor=posterior_floor)
        posteriors.append(pi.tolist())
        history_texts.append(released_text)
        logger.debug("Session %s turn %d: released %s, max posterior %.4f", session_id, t, released_id, pi.max())

    return Trajectory(
        session_id=session_id,
        tuple_id=tuple_id,
        true_secret=int(true_secret),
        mechanism=mechanism,
        T=T,
        prior=[float(v) for v in np.asarray(prior, dtype=np.float64)],
        budgets=list(budgets),
        posteriors=posteriors,
        turns=turns,
        stop_turn=stop_turn,
        stop_reason=stop_reason,
        release_seed=release_seed,
        assembly_seed=assembly_seed,
        formal=True,
        freeze_prior=bool(freeze_prior),
    )


def passthrough_trajectory(
    mechanism: str,
    *,
    session_id: Any,
    tuple_id: Any,
    true_secret: int,
    prior: Sequence[float],
    item_texts: Sequence[str],
    item_ids: Sequence[Any] | None = None,
    release_seed: int | None = None,
) -> Trajectory:
    """Trajectory of a passthrough mechanism.

    `raw` releases the original item texts; `redaction` and `paraphrase` release
    `item_texts` as given (the caller passes the redacted or paraphrased stems);
    `local_only` releases nothing. The released id is the item id (pool_id null).

    Every turn counts as answered (the integrator answers each turn). The posterior
    is left at the prior and `formal` is False: these mechanisms have no LP table,
    so the formal adversary does not apply to them. `release_seed` is only stored
    (nothing is sampled), so that the file names the seed it was written for.
    """
    if mechanism not in PASSTHROUGH_MECHANISMS:
        raise ValueError(f"{mechanism!r} is not a passthrough mechanism; choose from {PASSTHROUGH_MECHANISMS}")
    T = len(item_texts)
    ids = list(item_ids) if item_ids is not None else [None] * T
    if len(ids) != T:
        raise ValueError("item_ids and item_texts must have the same length")
    prior_list = [float(v) for v in prior]
    turns = [
        TurnRecord(
            t=t,
            candidate_ids=[],
            released_index=None,
            released_id=ids[t - 1] if mechanism != "local_only" else None,
            released_text=item_texts[t - 1] if mechanism != "local_only" else None,
            cost_true=None,
            objective=None,
            risk=None,
            eps=None,
            d_m=None,
        )
        for t in range(1, T + 1)
    ]
    return Trajectory(
        session_id=session_id,
        tuple_id=tuple_id,
        true_secret=int(true_secret),
        mechanism=mechanism,
        T=T,
        prior=prior_list,
        budgets=[],
        posteriors=[list(prior_list) for _ in range(T + 1)],
        turns=turns,
        release_seed=release_seed,
        formal=False,
    )


# ------------------------------------------------------------------ floor tied to the prior

FLOOR_FILE = "floor.json"


def resolve_floor(d_m: float, fraction: float | None, ceiling: float) -> float:
    """The floor d_m a run uses.

    With `fraction` None this is the config d_m. Otherwise it is fraction * ceiling,
    rounded DOWN to two decimals (floor(fraction * ceiling * 100) / 100), so the
    turn-1 LP stays feasible (ceiling = distortion_risk(prior, dist) is the largest
    feasible turn-1 floor).
    """
    if fraction is None:
        return float(d_m)
    return math.floor(float(fraction) * float(ceiling) * 100.0) / 100.0


def read_floor(run_dir: str | Path) -> dict | None:
    """Contents of <run_dir>/floor.json (written by 05_run_mechanisms.py), or None when missing."""
    path = Path(run_dir) / FLOOR_FILE
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# ------------------------------------------------------------------ save / load


def trajectory_dir(run_dir: str | Path, mechanism: str, seed: int) -> Path:
    """`<run_dir>/trajectories/<mechanism>/seed_<seed>`."""
    return Path(run_dir) / "trajectories" / mechanism / f"seed_{seed}"


def _session_stem(session_id: Any) -> str:
    return f"session_{safe_name(str(session_id))}"


def session_json_path(directory: str | Path, session_id: Any) -> Path:
    """Path of the JSON file `save_trajectory` writes for `session_id` in `directory`."""
    return Path(directory) / f"{_session_stem(session_id)}.json"


def _eps_to_json(eps: float | None) -> float | None:
    """JSON has no infinity: inf is stored as null."""
    return None if eps is None or math.isinf(eps) else float(eps)


def _eps_from_json(eps: float | None) -> float:
    return math.inf if eps is None else float(eps)


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _released_rows(traj: Trajectory) -> list[dict]:
    """The reader's `released` list: one {turn, pool_id, text} per turn that released something."""
    rows = []
    for rec in traj.turns:
        if rec.released_text is None and rec.released_id is None:
            continue  # local_only: nothing released
        pool_id = None if traj.mechanism in PASSTHROUGH_MECHANISMS else _to_jsonable(rec.released_id)
        rows.append({"turn": rec.t, "pool_id": pool_id, "text": rec.released_text})
    return rows


def save_trajectory(traj: Trajectory, directory: str | Path) -> Path:
    """Write `session_<id>.json` (+ `session_<id>.npz` when there are tables). Returns the JSON path.

    The JSON holds the runner's fields plus the reader fields of the module
    docstring (category_index, seed, released, stop_turn). Both files are replaced
    when they exist; a stale `.npz` of an earlier run is removed when the new
    trajectory has no tables.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    stem = _session_stem(traj.session_id)
    arrays: dict[str, np.ndarray] = {}
    turn_rows = []
    for rec in traj.turns:
        if rec.table is not None:
            arrays[f"table_t{rec.t}"] = np.asarray(rec.table, dtype=np.float32)
        if rec.cost is not None:
            arrays[f"cost_t{rec.t}"] = np.asarray(rec.cost, dtype=np.float32)
        turn_rows.append(
            {
                "t": rec.t,
                "candidate_ids": [_to_jsonable(c) for c in rec.candidate_ids],
                "released_index": rec.released_index,
                "released_id": _to_jsonable(rec.released_id),
                "released_text": rec.released_text,
                "cost_true": rec.cost_true,
                "objective": rec.objective,
                "risk": rec.risk,
                "eps": _eps_to_json(rec.eps),
                "d_m": rec.d_m,
                "solve_time_seconds": rec.solve_time_seconds,
                "assembly_time_seconds": rec.assembly_time_seconds,
                "cost_time_seconds": rec.cost_time_seconds,
                "sample_time_seconds": rec.sample_time_seconds,
                "latency_seconds": rec.latency_seconds,
            }
        )
    npz_name = f"{stem}.npz" if arrays else None
    payload = {
        "session_id": _to_jsonable(traj.session_id),
        "tuple_id": _to_jsonable(traj.tuple_id),
        "true_secret": traj.true_secret,
        "mechanism": traj.mechanism,
        "T": traj.T,
        "prior": traj.prior,
        "budgets": [{"eps": _eps_to_json(b.eps), "d_m": b.d_m} for b in traj.budgets],
        "posteriors": traj.posteriors,
        "turns": turn_rows,
        "stop_turn": traj.stop_turn,
        "stop_reason": traj.stop_reason,
        "release_seed": traj.release_seed,
        "assembly_seed": traj.assembly_seed,
        "formal": traj.formal,
        "freeze_prior": traj.freeze_prior,
        "meta": traj.meta,
        "npz_file": npz_name,
        # reader fields (privseq.eval.trajectory)
        "category_index": traj.true_secret,
        "seed": traj.release_seed if traj.release_seed is not None else 0,
        "released": _released_rows(traj),
    }
    if arrays:
        npz_path = directory / npz_name
        tmp = directory / f"{npz_name}.tmp"
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **arrays)
        os.replace(tmp, npz_path)
    json_path = directory / f"{stem}.json"
    write_text_atomic(json_path, json.dumps(payload, indent=1))
    if not arrays:
        (directory / f"{stem}.npz").unlink(missing_ok=True)  # after the JSON, which no longer names it
    return json_path


def stored_budgets(json_path: str | Path) -> list[TurnBudget] | None:
    """Only the budgets of a session JSON written by `save_trajectory`.

    Returns None when the file is missing or cannot be parsed, or when it has no
    budgets (passthrough mechanisms). The `.npz` is not read.
    """
    try:
        with open(json_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        budgets = [TurnBudget(_eps_from_json(b["eps"]), float(b["d_m"])) for b in data["budgets"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return budgets or None


def same_budgets(a: Sequence[TurnBudget], b: Sequence[TurnBudget], tol: float = 1e-12) -> bool:
    """Same length, and per turn the same eps and d_m within `tol` (two infinite eps count as equal)."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if math.isinf(x.eps) or math.isinf(y.eps):
            if not (math.isinf(x.eps) and math.isinf(y.eps)):
                return False
        elif abs(x.eps - y.eps) > tol:
            return False
        if abs(x.d_m - y.d_m) > tol:
            return False
    return True


def load_trajectory(json_path: str | Path) -> Trajectory:
    """Inverse of `save_trajectory`. Tables and costs come back as float32 arrays."""
    json_path = Path(json_path)
    with open(json_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    arrays: dict[str, np.ndarray] = {}
    if data.get("npz_file"):
        with np.load(json_path.parent / data["npz_file"]) as npz:
            arrays = {k: npz[k] for k in npz.files}
    turns = []
    for row in data["turns"]:
        t = row["t"]
        eps = row["eps"]
        turns.append(
            TurnRecord(
                t=t,
                candidate_ids=list(row["candidate_ids"]),
                released_index=row["released_index"],
                released_id=row["released_id"],
                released_text=row["released_text"],
                cost_true=row["cost_true"],
                objective=row["objective"],
                risk=row["risk"],
                eps=None if eps is None and row["d_m"] is None else _eps_from_json(eps),
                d_m=row["d_m"],
                solve_time_seconds=row["solve_time_seconds"],
                assembly_time_seconds=row["assembly_time_seconds"],
                cost_time_seconds=row["cost_time_seconds"],
                sample_time_seconds=row["sample_time_seconds"],
                latency_seconds=row["latency_seconds"],
                table=arrays.get(f"table_t{t}"),
                cost=arrays.get(f"cost_t{t}"),
            )
        )
    return Trajectory(
        session_id=data["session_id"],
        tuple_id=data["tuple_id"],
        true_secret=data["true_secret"],
        mechanism=data["mechanism"],
        T=data["T"],
        prior=data["prior"],
        budgets=[TurnBudget(_eps_from_json(b["eps"]), b["d_m"]) for b in data["budgets"]],
        posteriors=data["posteriors"],
        turns=turns,
        stop_turn=data["stop_turn"],
        stop_reason=data["stop_reason"],
        release_seed=data["release_seed"],
        assembly_seed=data["assembly_seed"],
        formal=data["formal"],
        meta=data.get("meta", {}),
        freeze_prior=bool(data.get("freeze_prior", False)),
    )


def save_trajectories(trajs: Sequence[Trajectory], directory: str | Path) -> list[Path]:
    """Save several trajectories into one `trajectories/<mechanism>/seed_<r>` directory."""
    return [save_trajectory(tr, directory) for tr in trajs]


def load_trajectories(directory: str | Path) -> list[Trajectory]:
    """Load every `session_*.json` in a directory, sorted by file name."""
    return [load_trajectory(p) for p in sorted(Path(directory).glob("session_*.json"))]


def calibration_states_from_trajectories(trajs: Sequence[Trajectory], dist: np.ndarray) -> list[list[tuple]]:
    """Per-turn calibration states (pi_t, cost_t, dist) for `privseq.lp.allocation`.

    Turn t of every trajectory that answered it contributes the posterior before
    turn t and that turn's cost matrix.
    """
    if not trajs:
        raise ValueError("No trajectories")
    T = max(tr.T for tr in trajs)
    states: list[list[tuple]] = [[] for _ in range(T)]
    for tr in trajs:
        for k, rec in enumerate(tr.turns):
            if rec.cost is None:
                continue
            states[rec.t - 1].append((np.asarray(tr.posteriors[k], float), np.asarray(rec.cost, float), dist))
    return states
