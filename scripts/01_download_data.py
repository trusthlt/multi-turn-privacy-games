#!/usr/bin/env python
# Download MedQA and/or CaseHOLD, cache the raw splits, and write QAItems.
from __future__ import annotations

import argparse
import logging

from privseq.config import DOMAINS, add_config_arguments, config_from_args
from privseq.data.items import write_items
from privseq.data.registry import DEFAULT_SPLITS, load_domain, processed_items_path
from privseq.logging_utils import setup_logging

logger = logging.getLogger("01_download_data")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download MedQA and/or CaseHOLD, cache the raw splits, and write QAItems.", formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arguments(parser)
    parser.add_argument(
        "--domain",
        choices=list(DOMAINS) + ["all"],
        default=None,
        help="Dataset to download. 'all' downloads both. Default: the config's domain, else 'all'.",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Directory for raw and processed data. Default: the config's paths.data_dir, else 'data'.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=None,
        help="Splits to load (e.g. train test). Default: all splits of the dataset "
        f"({', '.join(f'{d}: {list(s)}' for d, s in DEFAULT_SPLITS.items())}).",
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level (DEBUG, INFO, WARNING). Default: INFO.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)

    cfg_domain, cfg_data_dir = None, None
    if args.config is not None or args.overrides:
        cfg = config_from_args(args)
        cfg_domain, cfg_data_dir = cfg.domain, cfg.paths.data_dir

    domain = args.domain or cfg_domain or "all"
    data_dir = args.data_dir or cfg_data_dir or "data"
    domains = list(DOMAINS) if domain == "all" else [domain]

    for d in domains:
        items = load_domain(d, data_dir, splits=args.splits)
        out = processed_items_path(data_dir, d)
        n = write_items(out, items)
        logger.info("Wrote %d %s items to %s", n, d, out)


if __name__ == "__main__":
    main()
