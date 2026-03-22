import argparse

from src.training import run_cross_validation


def parse_args():
    parser = argparse.ArgumentParser(description="Run stratified cross-validation for one backbone model.")
    parser.add_argument("--model", required=True, choices=["resnet50", "densenet121", "mobilenetv2"], type=str)
    parser.add_argument("--manifest", required=True, type=str, help="CSV manifest for the combined train+val pool.")
    parser.add_argument("--output-root", type=str, default="outputs")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    run_cross_validation(args)


if __name__ == "__main__":
    main()
