import json
from pathlib import Path

import pandas as pd
from mtcnn import MTCNN
from PIL import Image


def _collect_image_files(root_dir):
    root = Path(root_dir)
    valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted([path for path in root.rglob("*") if path.suffix.lower() in valid_ext])


def _crop_face(image, detector, image_size, margin, min_confidence):
    detections = detector.detect_faces(image)
    detections = [d for d in detections if d.get("confidence", 0.0) >= min_confidence]
    if not detections:
        return None

    detection = max(detections, key=lambda d: d["confidence"])
    x, y, width, height = detection["box"]
    pad_x = int(width * margin)
    pad_y = int(height * margin)

    left = max(0, x - pad_x)
    top = max(0, y - pad_y)
    right = min(image.width, x + width + pad_x)
    bottom = min(image.height, y + height + pad_y)

    if right <= left or bottom <= top:
        return None

    return image.crop((left, top, right, bottom)).resize((image_size, image_size))


def preprocess_dataset_with_mtcnn(input_dir, output_dir, image_size=224, margin=0.2, min_confidence=0.90):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    detector = MTCNN()
    logs = []
    processed = 0
    skipped = 0
    failed = 0

    for class_dir in sorted([d for d in input_dir.iterdir() if d.is_dir()]):
        (output_dir / class_dir.name).mkdir(parents=True, exist_ok=True)

    for image_path in _collect_image_files(input_dir):
        class_name = image_path.parent.name
        relative_name = image_path.stem + ".png"
        output_path = output_dir / class_name / relative_name

        try:
            image = Image.open(image_path).convert("RGB")
            cropped = _crop_face(image, detector, image_size, margin, min_confidence)
            if cropped is None:
                skipped += 1
                logs.append(
                    {
                        "source_path": str(image_path),
                        "output_path": str(output_path),
                        "class_name": class_name,
                        "status": "skipped_no_face",
                    }
                )
                continue

            cropped.save(output_path)
            processed += 1
            logs.append(
                {
                    "source_path": str(image_path),
                    "output_path": str(output_path),
                    "class_name": class_name,
                    "status": "processed",
                }
            )
        except Exception as exc:  # pragma: no cover
            failed += 1
            logs.append(
                {
                    "source_path": str(image_path),
                    "output_path": str(output_path),
                    "class_name": class_name,
                    "status": f"failed: {exc}",
                }
            )

    pd.DataFrame(logs).to_csv(output_dir / "preprocessing_log.csv", index=False)
    summary = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "processed": processed,
        "skipped_no_face": skipped,
        "failed": failed,
        "total_images_seen": processed + skipped + failed,
    }
    (output_dir / "preprocessing_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
