import argparse

from src.drive_utils import mount_drive_if_needed
from src.preprocessing import preprocess_dataset_with_mtcnn


def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess a facial image dataset with MTCNN.")
    parser.add_argument("--input-dir", required=True, type=str, help="Raw dataset folder with one subfolder per class.")
    parser.add_argument("--output-dir", required=True, type=str, help="Output folder for cropped face images.")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--margin", type=float, default=0.2, help="Relative padding added around detected faces.")
    parser.add_argument("--min-confidence", type=float, default=0.90)
    parser.add_argument("--mount-drive", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.mount_drive:
        mount_drive_if_needed()
    preprocess_dataset_with_mtcnn(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        image_size=args.image_size,
        margin=args.margin,
        min_confidence=args.min_confidence,
    )


if __name__ == "__main__":
    main()
