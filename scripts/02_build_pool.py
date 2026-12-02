#!/usr/bin/env python
# Build and freeze the public candidate pool, plus its ablation subsets (Appendix C.2).
from __future__ import annotations

import argparse
import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path

from privseq.config import add_config_arguments, config_from_args
from privseq.data.items import read_items
from privseq.data.sessions import SessionTable
from privseq.io import write_jsonl_atomic
from privseq.layout import DataLayout, add_layout_arguments, layout_from_args, scheme_path_from_args
from privseq.llm.factory import add_backend_arguments, make_client, make_embedder
from privseq.logging_utils import setup_logging
from privseq.pool.build import (
    FILTERS,
    ForbiddenTermMatcher,
    build_pool,
    file_sha256,
    load_forbidden_terms,
    pool_config_hash,
    pool_counts,
    pool_subset,
    read_filler,
    read_manifest,
    read_pool,
    save_embeddings,
    write_manifest,
    write_pool,
)

logger = logging.getLogger("02_build_pool")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and freeze the public candidate pool, plus its ablation subsets (Appendix C.2).", formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    add_layout_arguments(parser)
    parser.add_argument(
        "--labeled-items", default=None,
        help="Labeled items JSONL (seed source and session item texts). Default: <work-dir>/qa_items_labeled.jsonl.",
    )
    parser.add_argument(
        "--filler", default=None, help="Filler prompt file, one per line. Default: pool.filler_file (configs/filler.txt)."
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Rebuild even if a frozen pool with a different config hash exists (overwrites it and its subsets).",
    )
    parser.add_argument(
        "--allow-small-pool", action="store_true",
        help="Accept fewer than pool_size surviving candidates (keep all of them) instead of stopping.",
    )
    parser.add_argument(
        "--subsets-only", action="store_true", help="Do not build the pool; only write missing subsets of the frozen pool."
    )
    add_backend_arguments(parser)
    return parser.parse_args()


def mock_respond(messages: list[dict]) -> str:
    """Deterministic fake generator for smoke tests (rewrites, distant questions, yes/no)."""
    prompt = messages[-1]["content"]
    h = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    if prompt.startswith("Read the text below. Does it refer to something"):
        # standalone judge: "yes" = depends on missing context (dropped); about 1 in 5 dropped
        return "no" if int(h[:2], 16) % 5 else "yes"
    if prompt.startswith("Write 15 short"):
        return "\n".join(f"What is a good everyday tip number {h[:6]}-{i}?" for i in range(15))
    words = prompt.split("Question:", 1)[-1].split()
    lines = []
    for i in range(15):
        start = (i * 3) % max(1, len(words) - 6)
        lines.append(f"{i + 1}. Could you explain {' '.join(words[start:start + 6 + i % 5])}?")
    return "\n".join(lines)


def write_subsets(layout: DataLayout, cfg, entries, parent_manifest: dict) -> None:
    for size in cfg.pool.subset_sizes:
        path = layout.pool_file(size)
        if size >= len(entries):
            logger.warning("Subset size %d >= pool size %d; skipped", size, len(entries))
            continue
        if path.exists() and layout.pool_manifest(size).exists():
            old = read_manifest(layout.pool_manifest(size))
            if old.get("parent_sha256") == parent_manifest["files"]["pool.jsonl"]:
                logger.info("Subset %s is frozen; kept", path)
                continue
        subset = pool_subset(entries, size, seed=cfg.pool.seed + size, generic_fraction=cfg.pool.generic_fraction)
        write_pool(path, subset)
        write_manifest(layout.pool_manifest(size), {
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "size": size,
            "subset_seed": cfg.pool.seed + size,
            "parent": str(layout.pool_file(None)),
            "parent_sha256": parent_manifest["files"]["pool.jsonl"],
            "parent_config_hash": parent_manifest["config_hash"],
            "embeddings": str(layout.pool_embeddings),
            "counts": pool_counts(subset),
            "files": {path.name: file_sha256(path)},
        })
        logger.info("Wrote subset %s: %s", path, pool_counts(subset))


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    cfg = config_from_args(args)
    layout = layout_from_args(args, cfg)
    scheme_path = scheme_path_from_args(args, cfg)
    labeled_path = Path(args.labeled_items) if args.labeled_items else layout.labeled_items
    filler_path = Path(args.filler or cfg.pool.filler_file)

    sessions = SessionTable.from_file(layout.sessions)
    if sessions.K != cfg.K:
        raise SystemExit(f"sessions.jsonl has K={sessions.K}, config K={cfg.K}")
    forbidden = load_forbidden_terms(scheme_path)
    inputs = {
        "sessions_sha256": file_sha256(layout.sessions),
        "labeled_sha256": file_sha256(labeled_path),
        "filler_sha256": file_sha256(filler_path),
        "forbidden_terms": forbidden,
    }
    config_hash = pool_config_hash(cfg, inputs)
    manifest_path = layout.pool_manifest(None)

    if manifest_path.exists() and layout.pool_file(None).exists():
        old = read_manifest(manifest_path)
        if old.get("config_hash") == config_hash or args.subsets_only:
            if old.get("config_hash") != config_hash:
                logger.warning("--subsets-only: frozen pool hash %s differs from current %s", old.get("config_hash"), config_hash)
            logger.info("Frozen pool %s (hash %s) found; not rebuilding", layout.pool_file(None), old.get("config_hash"))
            write_subsets(layout, cfg, read_pool(layout.pool_file(None)), old)
            return
        if not args.force:
            raise SystemExit(
                f"A frozen pool with config hash {old.get('config_hash')} exists in {layout.pool_dir}, "
                f"the current inputs hash to {config_hash}. Pass --force to rebuild (overwrites it)."
            )
        logger.warning("--force: rebuilding the pool over the frozen one")
    elif args.subsets_only:
        raise SystemExit(f"--subsets-only: no frozen pool in {layout.pool_dir}")

    labeled = read_items(labeled_path)
    by_id = {it.id: it for it in labeled}
    missing = sessions.all_item_ids() - set(by_id)
    if missing:
        raise SystemExit(f"{len(missing)} session items are not in {labeled_path}, e.g. {sorted(missing)[:5]}")
    session_items = [by_id[i] for i in sorted(sessions.all_item_ids())]

    generator = make_client(args, cfg, cfg.models.generator, "generator", mock_respond)
    embedder = make_embedder(args, cfg)
    result = build_pool(
        domain=cfg.domain,
        categories=sessions.category_names,
        labeled_items=labeled,
        session_items=session_items,
        generator=generator,
        embedder=embedder,
        matcher=ForbiddenTermMatcher(forbidden),
        filler_texts=read_filler(filler_path),
        pool_cfg=cfg.pool,
        pool_size=cfg.pool_size,
        K=cfg.K,
        label_field=cfg.sessions.label_field,
        allow_small_pool=args.allow_small_pool,
    )
    generator.close()

    write_jsonl_atomic(layout.pool_candidates, (c.to_log() for c in result.candidates))
    write_jsonl_atomic(layout.pool_seeds, ({"item_id": s.item_id, "category": s.category, "text": s.text}
                                           for s in result.seeds))
    write_pool(layout.pool_file(None), result.entries)
    save_embeddings(layout.pool_embeddings, result.embeddings)
    manifest = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_hash": config_hash,
        "domain": cfg.domain,
        "K": cfg.K,
        "categories": sessions.category_names,
        "pool_size_requested": cfg.pool_size,
        "models": {"generator": cfg.models.generator, "embedder": embedder.model_name},
        "pool_config": cfg.to_dict()["pool"],
        "inputs": {k: v for k, v in inputs.items() if k != "forbidden_terms"},
        "forbidden_terms": forbidden,
        "filter_order": list(FILTERS),
        "counts": {
            "generated": result.stats["generated"],
            "filters": [
                {"name": f.name, "in": f.n_in, "dropped": f.n_dropped, "out": f.n_out, "by_kind": f.by_kind}
                for f in result.filter_stats
            ],
            "subsample": result.stats["subsample"],
            "final": result.stats["final"],
        },
        "intent_cos_quantiles": result.stats.get("intent_cos_quantiles"),
        "vocabulary_drops_per_term": result.stats.get("vocabulary_drops_per_term"),
        "standalone_replies": result.stats.get("standalone_replies"),
        "embedding_dim": int(result.embeddings.shape[1]) if result.embeddings.size else 0,
        "files": {
            "pool.jsonl": file_sha256(layout.pool_file(None)),
            "pool_embeddings.npy": file_sha256(layout.pool_embeddings),
        },
    }
    write_manifest(manifest_path, manifest)
    logger.info("Froze pool: %s (%s)", layout.pool_file(None), result.stats["final"])
    write_subsets(layout, cfg, result.entries, manifest)


if __name__ == "__main__":
    main()
