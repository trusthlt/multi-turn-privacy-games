# Minimal, tolerant reader of mechanism trajectory files.
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Mapping, Sequence

from privseq.config import Config

logger = logging.getLogger(__name__)

TRAJECTORY_FIELDS = ("session_id", "tuple_id", "category_index", "mechanism", "seed", "released", "stop_turn")
RELEASED_FIELDS = ("turn", "pool_id", "text")
LOCAL_ONLY = "local_only"
RAW = "raw"


@dataclass(frozen=True)
class ReleasedTurn:
    turn: int
    pool_id: int | None
    text: str | None


@dataclass
class Trajectory:
    session_id: int
    tuple_id: int
    category_index: int
    mechanism: str
    seed: int
    released: list[ReleasedTurn]
    stop_turn: int | None
    extra: dict = field(default_factory=dict)

    @property
    def answered_turns(self) -> list[int]:
        return [r.turn for r in self.released]

    @property
    def stopped(self) -> bool:
        return self.stop_turn is not None


def _from_runner_layout(row: Mapping) -> dict:
    """Map the layout of privseq.mechanisms.sequential.save_trajectory to the reader fields.

    That writer stores `true_secret`, `release_seed` and `turns` [{t, released_id,
    released_text, ...}] instead of `category_index`, `seed` and `released`. A
    turn with a released text is an answered turn; for `raw` the released id is
    the item id, so pool_id is null; local_only turns release nothing.
    """
    out = dict(row)
    mechanism = str(row.get("mechanism"))
    released = []
    for turn in row.get("turns") or []:
        text = turn.get("released_text")
        rid = turn.get("released_id")
        if mechanism == LOCAL_ONLY or (text is None and rid is None):
            continue
        pool_id = rid if (mechanism != RAW and isinstance(rid, int) and not isinstance(rid, bool)) else None
        released.append({"turn": turn["t"], "pool_id": pool_id, "text": text})
    out["released"] = released
    out.setdefault("category_index", row.get("true_secret"))
    out.setdefault("seed", row.get("release_seed") if row.get("release_seed") is not None else 0)
    return out


def parse_trajectory(row: Mapping, where: str = "<trajectory>") -> Trajectory:
    """Build a Trajectory from a decoded JSON object (extra fields go to .extra).

    The reader fields (module docstring) are read directly; a file in the
    runner's turns-based layout (no `released`, has `turns`) is mapped first.
    """
    if "released" not in row and "turns" in row:
        row = _from_runner_layout(row)
    missing = [k for k in TRAJECTORY_FIELDS if k not in row]
    if missing:
        raise ValueError(f"{where}: missing trajectory fields {missing}")
    released = []
    for i, r in enumerate(row["released"] or []):
        if "turn" not in r or "pool_id" not in r:
            raise ValueError(f"{where}: released[{i}] needs 'turn' and 'pool_id'")
        pool_id = r["pool_id"]
        text = r.get("text")
        if pool_id is None and text is None:
            raise ValueError(f"{where}: released[{i}] has neither pool_id nor text")
        released.append(ReleasedTurn(int(r["turn"]), None if pool_id is None else int(pool_id), text))
    released.sort(key=lambda r: r.turn)
    turns = [r.turn for r in released]
    if len(set(turns)) != len(turns):
        raise ValueError(f"{where}: duplicate released turns {turns}")
    stop = row["stop_turn"]
    return Trajectory(
        session_id=int(row["session_id"]),
        tuple_id=int(row["tuple_id"]),
        category_index=int(row["category_index"]),
        mechanism=str(row["mechanism"]),
        seed=int(row["seed"]),
        released=released,
        stop_turn=None if stop is None else int(stop),
        extra={k: v for k, v in row.items() if k not in TRAJECTORY_FIELDS},
    )


def read_trajectory(path: str | Path) -> Trajectory:
    with open(path, "r", encoding="utf-8") as fh:
        return parse_trajectory(json.load(fh), where=str(path))


def trajectory_dir(run_dir: str | Path, mechanism: str, seed: int) -> Path:
    return Path(run_dir) / "trajectories" / mechanism / f"seed_{seed}"


def _session_number(path: Path) -> tuple[int, str]:
    m = re.search(r"(\d+)", path.stem)
    return (int(m.group(1)) if m else -1, path.name)


def iter_trajectories(run_dir: str | Path, mechanism: str, seed: int) -> Iterator[Trajectory]:
    """Every session_*.json of one mechanism and seed, in session-id order."""
    folder = trajectory_dir(run_dir, mechanism, seed)
    for path in sorted(folder.glob("session_*.json"), key=_session_number):
        yield read_trajectory(path)


def discover_mechanisms(run_dir: str | Path) -> list[str]:
    root = Path(run_dir) / "trajectories"
    return sorted(p.name for p in root.iterdir() if p.is_dir()) if root.exists() else []


def prior_weights(cfg: Config) -> list[float]:
    """pi_1 as a list of K floats (uniform or explicit priors only)."""
    if cfg.prior.kind == "uniform":
        return [1.0 / cfg.K] * cfg.K
    if cfg.prior.kind == "explicit":
        return list(cfg.prior.weights)
    raise ValueError("Importance weights need a fixed prior (uniform or explicit), got dirichlet")


def importance_weights(prior: Sequence[float]) -> list[float]:
    """w(s) = K * pi_1(s): averages over the balanced sessions become expectations under pi_1."""
    K = len(prior)
    return [K * float(p) for p in prior]


def weighted_mean(values: Sequence[float], weights: Sequence[float]) -> float:
    total = float(sum(weights))
    if total <= 0:
        return float("nan")
    return float(sum(v * w for v, w in zip(values, weights)) / total)
