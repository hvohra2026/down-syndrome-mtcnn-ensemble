import argparse

from src.training import train_final_model


def parse_args():
    parser = argparse.ArgumentParser(description="Train one final model and evaluate on val, test, and external sets.")
    parser.add_argument("--model", required=True, choices=["resnet50", "densenet121", "mobilenetv2"], type=str)
    parser.add_argument("--split-dir", required=True, type=str, help="Directory containing train/val/test manifests.")
    parser.add_argument("--output-root", type=str, default="outputs")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fine-tune", action="store_true", help="Unfreeze the top backbone layers after warmup.")
    parser.add_argument("--fine-tune-at", type=int, default=20, help="Number of top backbone layers to unfreeze.")
    parser.add_argument("--warmup-epochs", type=int, default=5)
    return parser.parse_args()


def main():
    args = parse_args()
    train_final_model(args)


if __name__ == "__main__":
    main()
