"""Command-line entry point.

python main.py train                      # full run on data/raw/paysim_fraud_detection_dataset.csv
python main.py train --synthetic 20000 --quick    # smoke test, no dataset needed
python main.py predict --input new.csv --output scored.csv
"""

import argparse
import sys

import src.config as cfg
from src.workflow import run_prediction, run_training


def build_parser():
    parser = argparse.ArgumentParser(description="Bank transaction fraud detection")
    sub = parser.add_subparsers(dest="command")

    train = sub.add_parser("train", help="train, tune thresholds, evaluate and save models")
    train.add_argument("--models", nargs="+", choices=cfg.MODEL_NAMES, help="subset of models")
    train.add_argument(
        "--imbalance",
        choices=["class_weight", "smote", "none"],
        default=cfg.IMBALANCE_STRATEGY,
        help="how to handle class imbalance (one strategy at a time)",
    )
    train.add_argument(
        "--split",
        choices=["stratified", "temporal"],
        default=cfg.SPLIT_STRATEGY,
        help="random stratified split, or train on earlier steps and test on later ones",
    )
    train.add_argument("--data", help="path to the PaySim CSV (default: data/raw/...)")
    train.add_argument("--sample", type=int, help="random row sample, for quick experiments")
    train.add_argument("--synthetic", type=int, metavar="N", help="use N generated rows instead")
    train.add_argument("--quick", action="store_true", help="tiny hyperparameter search")
    train.add_argument(
        "--jobs",
        type=int,
        help=f"parallel search workers (default {cfg.default_n_jobs()}); lower it if RAM runs out",
    )

    predict = sub.add_parser("predict", help="score a CSV of transactions")
    predict.add_argument(
        "--input", required=True, help="CSV with step,type,amount,oldbalanceOrg,oldbalanceDest"
    )
    predict.add_argument("--output", help="where to write the scored CSV")
    predict.add_argument("--model", choices=cfg.MODEL_NAMES, help="default: best model of last run")
    predict.add_argument("--threshold", type=float, help="override the tuned threshold")
    return parser


def main(argv=None):
    try:
        return _run(argv)
    except (FileNotFoundError, ValueError) as exc:  # user-facing problems, not bugs
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def _run(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "predict":
        result = run_prediction(
            args.input, args.output, model_name=args.model, threshold=args.threshold
        )
        print(result.head(20).to_string(index=False))
        print(f"\n{int(result['is_fraud'].sum())} of {len(result)} transactions flagged as fraud")
        return 0

    if args.command is None:  # keep `python main.py` working as before
        args = parser.parse_args(["train"])

    run_training(
        model_names=args.models,
        imbalance=args.imbalance,
        split=args.split,
        sample=args.sample,
        synthetic=args.synthetic,
        quick=args.quick,
        data_path=args.data,
        n_jobs=args.jobs,
    )
    print("\nPipeline completed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
