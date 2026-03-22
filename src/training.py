from pathlib import Path

import pandas as pd
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from src.data import build_dataframe_generator, load_manifest
from src.evaluation import evaluate_binary_classifier, save_cv_summary, save_training_history
from src.models import MODEL_CONFIG, build_model, get_compile_metrics, unfreeze_top_layers


def _callbacks(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, verbose=1),
        ModelCheckpoint(filepath=str(output_dir / "best_model.keras"), monitor="val_loss", save_best_only=True),
    ]


def _class_names_from_df(df):
    order = df[["label", "class_name"]].drop_duplicates().sort_values("label")
    return order["class_name"].tolist()


def run_cross_validation(args):
    tf.random.set_seed(args.seed)
    df = load_manifest(args.manifest)
    class_names = _class_names_from_df(df)

    output_dir = Path(args.output_root) / "cross_validation" / args.model
    output_dir.mkdir(parents=True, exist_ok=True)

    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_metrics = []

    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(df["filepath"], df["label"]), start=1):
        fold_dir = output_dir / f"fold_{fold_idx}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)
        train_df.to_csv(fold_dir / "train_manifest.csv", index=False)
        val_df.to_csv(fold_dir / "val_manifest.csv", index=False)

        train_gen = build_dataframe_generator(train_df, args.model, args.img_size, args.batch_size, training=True, shuffle=True, seed=args.seed)
        val_gen = build_dataframe_generator(val_df, args.model, args.img_size, args.batch_size, training=False, shuffle=False, seed=args.seed)

        model, _ = build_model(args.model, args.img_size, args.learning_rate)
        history = model.fit(train_gen, validation_data=val_gen, epochs=args.epochs, callbacks=_callbacks(fold_dir), verbose=1)
        save_training_history(history, fold_dir / "training_history.png")

        val_gen.reset()
        y_prob = model.predict(val_gen).ravel()
        metrics = evaluate_binary_classifier(val_df["label"].values, y_prob, class_names, fold_dir, prefix="fold_validation")
        metrics["fold"] = fold_idx
        fold_metrics.append(metrics)

    metrics_df = pd.DataFrame(fold_metrics)
    save_cv_summary(metrics_df, output_dir, MODEL_CONFIG[args.model]["display_name"])
    print(metrics_df)


def train_final_model(args):
    tf.random.set_seed(args.seed)
    split_dir = Path(args.split_dir)
    output_dir = Path(args.output_root) / "final_models" / args.model
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = load_manifest(split_dir / "train_manifest.csv")
    val_df = load_manifest(split_dir / "val_manifest.csv")
    test_df = load_manifest(split_dir / "test_manifest.csv")
    external_manifest = split_dir / "external_manifest.csv"
    external_df = load_manifest(external_manifest) if external_manifest.exists() else None

    class_names = _class_names_from_df(train_df)

    train_gen = build_dataframe_generator(train_df, args.model, args.img_size, args.batch_size, training=True, shuffle=True, seed=args.seed)
    val_gen = build_dataframe_generator(val_df, args.model, args.img_size, args.batch_size, training=False, shuffle=False, seed=args.seed)

    model, base_model = build_model(args.model, args.img_size, args.learning_rate)
    warmup_history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.warmup_epochs if args.fine_tune else args.epochs,
        callbacks=_callbacks(output_dir / "warmup"),
        verbose=1,
    )

    histories = [warmup_history]

    if args.fine_tune:
        unfreeze_top_layers(base_model, args.fine_tune_at)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate * 0.1),
            loss="binary_crossentropy",
            metrics=get_compile_metrics(),
        )
        fine_tune_history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=args.epochs,
            callbacks=_callbacks(output_dir / "fine_tune"),
            verbose=1,
        )
        histories.append(fine_tune_history)

    merged_history = {}
    for history in histories:
        for key, values in history.history.items():
            merged_history.setdefault(key, []).extend(values)

    history_wrapper = type("HistoryWrapper", (), {"history": merged_history})()
    save_training_history(history_wrapper, output_dir / "training_history.png")
    model.save(output_dir / "final_model.keras")

    for split_name, split_df in [("validation", val_df), ("test", test_df)]:
        split_gen = build_dataframe_generator(split_df, args.model, args.img_size, args.batch_size, training=False, shuffle=False, seed=args.seed)
        split_gen.reset()
        y_prob = model.predict(split_gen).ravel()
        eval_dir = output_dir / split_name
        metrics = evaluate_binary_classifier(split_df["label"].values, y_prob, class_names, eval_dir, prefix=split_name)
        pd.DataFrame(
            {
                "filepath": split_df["filepath"],
                "class_name": split_df["class_name"],
                "label": split_df["label"],
                "y_prob": y_prob,
            }
        ).to_csv(eval_dir / f"{split_name}_predictions_detailed.csv", index=False)
        print(split_name, metrics)

    if external_df is not None and not external_df.empty:
        ext_gen = build_dataframe_generator(external_df, args.model, args.img_size, args.batch_size, training=False, shuffle=False, seed=args.seed)
        ext_gen.reset()
        y_prob = model.predict(ext_gen).ravel()
        eval_dir = output_dir / "external_test"
        metrics = evaluate_binary_classifier(external_df["label"].values, y_prob, class_names, eval_dir, prefix="external_test")
        pd.DataFrame(
            {
                "filepath": external_df["filepath"],
                "class_name": external_df["class_name"],
                "label": external_df["label"],
                "y_prob": y_prob,
            }
        ).to_csv(eval_dir / "external_test_predictions_detailed.csv", index=False)
        print("external_test", metrics)
