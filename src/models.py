import tensorflow as tf
from tensorflow.keras.applications import DenseNet121, MobileNetV2, ResNet50
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model


MODEL_CONFIG = {
    "resnet50": {"builder": ResNet50, "preprocess": resnet_preprocess, "display_name": "ResNet50"},
    "densenet121": {"builder": DenseNet121, "preprocess": densenet_preprocess, "display_name": "DenseNet121"},
    "mobilenetv2": {"builder": MobileNetV2, "preprocess": mobilenet_preprocess, "display_name": "MobileNetV2"},
}


def get_preprocess_fn(model_name):
    return MODEL_CONFIG[model_name]["preprocess"]


def get_compile_metrics():
    return [
        "accuracy",
        tf.keras.metrics.AUC(name="roc_auc"),
        tf.keras.metrics.AUC(name="pr_auc", curve="PR"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
    ]


def build_model(model_name, img_size, learning_rate):
    base_model = MODEL_CONFIG[model_name]["builder"](
        weights="imagenet",
        include_top=False,
        input_shape=(img_size, img_size, 3),
    )
    for layer in base_model.layers:
        layer.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.5)(x)
    output = Dense(1, activation="sigmoid")(x)

    model = Model(inputs=base_model.input, outputs=output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=get_compile_metrics(),
    )
    return model, base_model


def unfreeze_top_layers(base_model, num_layers):
    if num_layers <= 0:
        return
    for layer in base_model.layers[-num_layers:]:
        layer.trainable = True
