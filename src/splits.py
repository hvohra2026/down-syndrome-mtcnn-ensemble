import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def _collect_dataset_records(dataset_dir):
    dataset_dir = Path(dataset_dir)
    records = []
    class_dirs = sorted([d for d in dataset_dir.iterdir() if d.is_dir()])
    class_to_label = {class_dir.name: idx for idx, class_dir in enumerate(class_dirs)}

    valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for class_dir in class_dirs:
        for image_path in sorted(class_dir.rglob("*")):
            if image_path.suffix.lower() in valid_ext:
                records.append(
                    {
                        "filepath": str(image_path.resolve()),
                        "class_name": class_dir.name,
                        "label": class_to_label[class_dir.name],
                    }
                )
    return pd.DataFrame(records), class_to_label


def _write_manifest(df, output_path):
    df = df.sort_values("filepath").reset_index(drop=True)
    df.to_csv(output_path, index=False)


def _split_counts(df, split_name):
    counts = df["class_name"].value_counts().sort_index().to_dict()
    counts["total"] = int(len(df))
    counts["split"] = split_name
    return counts


def create_split_manifests(dataset_dir, output_dir, external_dir=None, val_size=0.15, test_size=0.15, seed=42):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df, class_to_label = _collect_dataset_records(dataset_dir)
    if df.empty:
        raise ValueError("No images were found in the preprocessed dataset directory.")

    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df["label"],
        random_state=seed,
    )

    adjusted_val_size = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=adjusted_val_size,
        stratify=train_val_df["label"],
        random_state=seed,
    )

    train_val_df = pd.concat([train_df, val_df], ignore_index=True)

    _write_manifest(train_df, output_dir / "train_manifest.csv")
    _write_manifest(val_df, output_dir / "val_manifest.csv")
    _write_manifest(test_df, output_dir / "test_manifest.csv")
    _write_manifest(train_val_df, output_dir / "train_val_manifest.csv")

    summary_rows = [
        _split_counts(train_df, "train"),
        _split_counts(val_df, "validation"),
        _split_counts(test_df, "test"),
        _split_counts(train_val_df, "train_val"),
    ]

    if external_dir:
        external_df, _ = _collect_dataset_records(external_dir)
        if not external_df.empty:
            _write_manifest(external_df, output_dir / "external_manifest.csv")
            summary_rows.append(_split_counts(external_df, "external_test"))

    summary_df = pd.DataFrame(summary_rows).fillna(0)
    summary_df.to_csv(output_dir / "split_summary.csv", index=False)

    details = {
        "dataset_dir": str(Path(dataset_dir).resolve()),
        "output_dir": str(output_dir.resolve()),
        "external_dir": str(Path(external_dir).resolve()) if external_dir else None,
        "seed": seed,
        "val_size": val_size,
        "test_size": test_size,
        "class_to_label": class_to_label,
        "total_images": int(len(df)),
        "split_counts": summary_df.to_dict(orient="records"),
    }
    (output_dir / "split_details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(json.dumps(details, indent=2))
