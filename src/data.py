from pathlib import Path

import pandas as pd
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from src.models import get_preprocess_fn


def load_manifest(manifest_path):
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    return pd.read_csv(manifest_path)


def build_dataframe_generator(df, model_name, img_size, batch_size, training, shuffle, seed):
    preprocess_fn = get_preprocess_fn(model_name)
    if training:
        datagen = ImageDataGenerator(
            preprocessing_function=preprocess_fn,
            rotation_range=20,
            zoom_range=0.2,
            horizontal_flip=True,
            width_shift_range=0.1,
            height_shift_range=0.1,
            brightness_range=(0.9, 1.1),
        )
    else:
        datagen = ImageDataGenerator(preprocessing_function=preprocess_fn)

    generator = datagen.flow_from_dataframe(
        dataframe=df.copy(),
        x_col="filepath",
        y_col="label",
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="raw",
        shuffle=shuffle,
        seed=seed,
    )
    return generator
