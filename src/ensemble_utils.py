from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import evaluate_binary_classifier


def _normalize_weights(model_names, weights):
    if weights is None:
        return np.ones(len(model_names), dtype=float) / len(model_names)
    if len(weights) != len(model_names):
        raise ValueError("Number of weights must match number of models.")
    weights = np.asarray(weights, dtype=float)
    if np.any(weights < 0):
        raise ValueError("Weights must be non-negative.")
    total = weights.sum()
    if total <= 0:
        raise ValueError("At least one weight must be greater than zero.")
    return weights / total


def _load_prediction_frame(output_root, model_name, split_name):
    path = Path(output_root) / "final_models" / model_name / split_name / f"{split_name}_predictions_detailed.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df = df.sort_values("filepath").reset_index(drop=True)
    df = df.rename(columns={"y_prob": f"y_prob_{model_name}"})
    return df


def run_ensemble_from_saved_predictions(models, output_root, weights=None, threshold=0.5):
    base_weights = _normalize_weights(models, weights)
    output_root = Path(output_root)
    ensemble_root = output_root / "ensemble"
    ensemble_root.mkdir(parents=True, exist_ok=True)

    for split_name in ["validation", "test", "external_test"]:
        merged = None
        used_models = []

        for model_name in models:
            frame = _load_prediction_frame(output_root, model_name, split_name)
            if frame is None:
                continue
            used_models.append(model_name)
            merge_cols = ["filepath", "class_name", "label"]
            merged = frame if merged is None else merged.merge(frame, on=merge_cols, how="inner")

        if merged is None or merged.empty:
            continue

        if len(used_models) == len(models):
            weights_for_use = base_weights
        else:
            indices = [models.index(model_name) for model_name in used_models]
            weights_for_use = base_weights[indices]
            weights_for_use = weights_for_use / weights_for_use.sum()

        prob_cols = [f"y_prob_{model_name}" for model_name in used_models]
        probabilities = merged[prob_cols].to_numpy()
        merged["ensemble_prob"] = np.average(probabilities, axis=1, weights=weights_for_use)

        class_order = merged[["label", "class_name"]].drop_duplicates().sort_values("label")
        class_names = class_order["class_name"].tolist()

        split_dir = ensemble_root / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        merged.to_csv(split_dir / f"{split_name}_ensemble_predictions.csv", index=False)
        metrics = evaluate_binary_classifier(
            y_true=merged["label"].values,
            y_prob=merged["ensemble_prob"].values,
            class_names=class_names,
            output_dir=split_dir,
            prefix=f"{split_name}_ensemble",
            threshold=threshold,
        )
        (split_dir / "models_used.txt").write_text("\n".join(used_models), encoding="utf-8")
        (split_dir / "weights_used.txt").write_text(",".join(map(str, weights_for_use.tolist())), encoding="utf-8")
        print(split_name, metrics)
