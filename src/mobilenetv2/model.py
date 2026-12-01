"""MobileNetV2 with a new classifier head, built with Keras.

The model takes raw pixels (0 to 255) and does its own scaling, so the
arrays from data.py can be fed in directly. The steps inside the model are:

    pixels / 255  ->  augmentation (training only)  ->  scale to -1..1
    ->  MobileNetV2  ->  global average pooling  ->  dropout
    ->  dense softmax

The augmentation values match the ones in Zinah's preprocessing notebook.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .gtsrb import IMG_SIZE

BASE_NAME = "mobilenetv2_base"
LAST_GROUP = 16  # block_16 and the final 1x1 conv count as the last group


def build_augmentation():
    return keras.Sequential(
        [
            layers.RandomRotation(0.05),
            layers.RandomZoom(0.10),
            layers.RandomBrightness(factor=0.15, value_range=(0.0, 1.0)),
        ],
        name="augmentation",
    )


def build_mobilenetv2(
    num_classes,
    img_size=IMG_SIZE,
    dropout=0.2,
    pretrained=True,
    trainable_blocks=0,
    augment=True,
):
    """Load MobileNetV2 and add a head for num_classes.

    trainable_blocks controls how much of the backbone is fine-tuned:
        0   only the new head is trained
        n   the head plus the last n of the 16 blocks
        -1  the whole network
    """
    base = keras.applications.MobileNetV2(
        input_shape=(*img_size, 3),
        include_top=False,
        weights="imagenet" if pretrained else None,
        name=BASE_NAME,
    )
    inputs = keras.Input(shape=(*img_size, 3), name="pixels")
    x = layers.Rescaling(1.0 / 255)(inputs)
    if augment:
        x = build_augmentation()(x)
    x = layers.Rescaling(2.0, offset=-1.0)(
        x
    )  # same as mobilenet_v2.preprocess_input
    x = base(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="head")(x)
    model = keras.Model(inputs, outputs, name="mobilenetv2_classifier")
    set_trainable(model, trainable_blocks)
    return model


def block_group(layer_name):
    """Which of the 16 groups a MobileNetV2 layer belongs to (0 is the
    stem)."""
    if layer_name.startswith("block_"):
        return int(layer_name.split("_")[1])
    if layer_name in ("Conv_1", "Conv_1_bn", "out_relu"):
        return LAST_GROUP
    return 0


def set_trainable(model, trainable_blocks):
    """Freeze or unfreeze backbone layers.

    The head is always trainable.     BatchNorm layers in frozen blocks stay in
    inference mode, so they keep the     pre-trained mean and variance. Call
    model.compile again after this.
    """
    base = model.get_layer(BASE_NAME)
    base.trainable = trainable_blocks != 0
    first_group = LAST_GROUP - trainable_blocks + 1
    # Set every layer on its own. Keras skips the base-level switch when its
    # value has not changed, so the layer flags from an earlier call would
    # stay.
    for layer in base.layers:
        layer.trainable = trainable_blocks < 0 or (
            trainable_blocks > 0 and block_group(layer.name) >= first_group
        )
    model.get_layer("head").trainable = True


def count_parameters(model):
    """Return (total, trainable) parameter counts."""
    total = model.count_params()
    trainable = int(sum(tf.size(w).numpy() for w in model.trainable_weights))
    return int(total), trainable
