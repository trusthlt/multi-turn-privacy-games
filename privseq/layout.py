# Standard file locations of the frozen data artifacts of one domain and label scheme.
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from privseq.config import Config

DEFAULT_SCHEMES = {
    "medqa": "configs/labels/medqa_hierarchical.yaml",
    "casehold": "configs/labels/casehold_areas.yaml",
}


@dataclass(frozen=True)
class DataLayout:
    """Paths inside one work directory (see the module docstring)."""

    root: Path

    @property
    def labeled_items(self) -> Path:
        return self.root / "qa_items_labeled.jsonl"

    @property
    def prefilter_dir(self) -> Path:
        return self.root / "prefilter"

    @property
    def prefilter_items(self) -> Path:
        return self.prefilter_dir / "items.jsonl"

    @property
    def prefilter_answers(self) -> Path:
        return self.prefilter_dir / "answers.jsonl"

    @property
    def prefilter_summary(self) -> Path:
        return self.prefilter_dir / "summary.json"

    @property
    def sessions_dir(self) -> Path:
        return self.root / "sessions"

    @property
    def sessions(self) -> Path:
        return self.sessions_dir / "sessions.jsonl"

    @property
    def sessions_summary(self) -> Path:
        return self.sessions_dir / "summary.json"

    @property
    def pool_dir(self) -> Path:
        return self.root / "pool"

    def pool_file(self, size: int | None = None) -> Path:
        """The full pool (size None) or a frozen subset pool_<size>.jsonl."""
        return self.pool_dir / ("pool.jsonl" if size is None else f"pool_{size}.jsonl")

    def pool_manifest(self, size: int | None = None) -> Path:
        return self.pool_dir / ("manifest.json" if size is None else f"pool_{size}.manifest.json")

    @property
    def pool_embeddings(self) -> Path:
        return self.pool_dir / "pool_embeddings.npy"

    @property
    def pool_candidates(self) -> Path:
        return self.pool_dir / "candidates.jsonl"

    @property
    def pool_seeds(self) -> Path:
        return self.pool_dir / "seeds.jsonl"

    @property
    def pool_answers(self) -> Path:
        return self.pool_dir / "answers.jsonl"

    @property
    def reference_dir(self) -> Path:
        return self.root / "reference"

    @property
    def reference_items(self) -> Path:
        return self.reference_dir / "reference_items.jsonl"

    @property
    def reference_answers(self) -> Path:
        return self.reference_dir / "answers.jsonl"

    @property
    def reference_q_raw(self) -> Path:
        return self.reference_dir / "q_pub_raw.npz"

    @property
    def cost_dir(self) -> Path:
        return self.root / "cost"

    @property
    def judge_cache(self) -> Path:
        return self.cost_dir / "oracle_judgments.jsonl"


def default_scheme_path(domain: str) -> str:
    """Label scheme used when --scheme is not given."""
    return DEFAULT_SCHEMES[domain]


def work_dir_name(cfg: Config, scheme_path: str | Path) -> str:
    """Name of the default work directory: the scheme file stem, plus '__parent' when
    sessions.label_field is 'parent_category' (the parents of a hierarchical scheme)."""
    stem = Path(scheme_path).stem
    return stem + "__parent" if cfg.sessions.label_field == "parent_category" else stem


def add_layout_arguments(parser: argparse.ArgumentParser) -> None:
    """Add --scheme and --work-dir (used by every script after 01b_label)."""
    parser.add_argument(
        "--scheme",
        default=None,
        help="Label scheme YAML (category order, forbidden terms). Default: "
        + ", ".join(f"{d}: {p}" for d, p in DEFAULT_SCHEMES.items()) + ".",
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help="Work directory holding the labeled items and all frozen data artifacts. "
        "Default: <data_dir>/labeled/<domain>/<scheme file stem>[__parent] (where 01b_label.py writes; "
        "'__parent' when sessions.label_field is parent_category).",
    )


def scheme_path_from_args(args: argparse.Namespace, cfg: Config) -> Path:
    return Path(args.scheme or default_scheme_path(cfg.domain))


def layout_from_args(args: argparse.Namespace, cfg: Config) -> DataLayout:
    """DataLayout from --work-dir, or from the data_dir, domain and work_dir_name()."""
    if args.work_dir:
        return DataLayout(Path(args.work_dir))
    name = work_dir_name(cfg, scheme_path_from_args(args, cfg))
    return DataLayout(Path(cfg.paths.data_dir) / "labeled" / cfg.domain / name)
