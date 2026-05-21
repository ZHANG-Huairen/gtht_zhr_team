from __future__ import annotations

import argparse
import os
from pathlib import Path

_CACHE_ROOT = (Path(__file__).resolve().parent / "outputs" / ".cache").resolve()
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
_MPL_CONFIG_DIR = _CACHE_ROOT / "matplotlib"
_MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(_MPL_CONFIG_DIR)
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")

from factor_model import get_config, run_cv_training
from factor_model import (
    run_dual_stream_cv_training,
    run_tiny_sequence_cv_training,
    run_xsy_dual_cv_training,
)
from backtest import run_backtest_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment",
        choices=["full_v1", "dual_stream_gru_lgbm", "tiny_seq_gru_lgbm", "xsy_dual_lgbm"],
        default="full_v1",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Rebuild cached feature matrix before training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = get_config()
    if args.experiment == "dual_stream_gru_lgbm":
        train_result = run_dual_stream_cv_training(
            config=config,
            experiment_name=args.experiment,
            force_rebuild=args.force_rebuild,
        )
    elif args.experiment == "tiny_seq_gru_lgbm":
        train_result = run_tiny_sequence_cv_training(
            config=config,
            experiment_name=args.experiment,
            force_rebuild=args.force_rebuild,
        )
    elif args.experiment == "xsy_dual_lgbm":
        train_result = run_xsy_dual_cv_training(
            config=config,
            experiment_name=args.experiment,
            force_rebuild=args.force_rebuild,
        )
    else:
        train_result = run_cv_training(
            config=config,
            experiment_name=args.experiment,
            force_rebuild=args.force_rebuild,
        )
    backtest_result = run_backtest_pipeline(
        output_dir=config.output_dir,
        experiment_name=args.experiment,
    )

    print("Training summary:")
    print(train_result["summary"])
    print("Backtest summary:")
    print(backtest_result["summary"])


if __name__ == "__main__":
    main()
