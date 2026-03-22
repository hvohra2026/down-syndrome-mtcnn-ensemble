import argparse

from src.ensemble_utils import run_ensemble_from_saved_predictions


def parse_args():
    parser = argparse.ArgumentParser(description="Run a soft-voting ensemble from saved model predictions.")
    parser.add_argument("--models", nargs="+", required=True, choices=["resnet50", "densenet121", "mobilenetv2"])
    parser.add_argument("--output-root", type=str, default="outputs")
    parser.add_argument("--weights", nargs="*", type=float, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def main():
    args = parse_args()
    run_ensemble_from_saved_predictions(
        models=args.models,
        output_root=args.output_root,
        weights=args.weights,
        threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
