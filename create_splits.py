import argparse

from src.splits import create_split_manifests


def parse_args():
    parser = argparse.ArgumentParser(description="Create stratified train, validation, and test splits.")
    parser.add_argument("--dataset-dir", required=True, type=str, help="Preprocessed dataset directory.")
    parser.add_argument("--output-dir", required=True, type=str, help="Directory where split manifests will be saved.")
    parser.add_argument("--external-dir", type=str, default=None, help="Optional preprocessed external test directory.")
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    create_split_manifests(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        external_dir=args.external_dir,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
