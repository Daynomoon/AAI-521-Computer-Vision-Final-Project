"""Score a trained model on test images that have been changed on purpose.

Two sets of tests live here:

* The team tests (evaluate_team_robustness) copy the degradation functions
  and settings from the custom CNN notebook, so both models see the same
  changed images.
* The severity sweep (evaluate_robustness) tries several strengths of each
  change.
"""

import numpy as np
import pandas as pd
import tensorflow as tf

from .metrics import compute_metrics
from .perturbations import DEFAULT_CONDITIONS
from .train import predict


def apply_condition(x, fn, seed=0):
    """Apply one change to every image in x (uint8, N x H x W x 3).

    Image i gets seed + i.
    """
    return np.stack([fn(img, seed + i) for i, img in enumerate(x)])


def evaluate_robustness(
    model, x_test, y_test, conditions=None, batch_size=128, seed=0
):
    """Return a DataFrame with one row of metrics per condition.

    The clean row uses the images as they are, so it matches the test score
    exactly.
    """
    conditions = conditions or DEFAULT_CONDITIONS
    rows = []
    for family, label, fn in conditions:
        x = x_test if family == "clean" else apply_condition(x_test, fn, seed)
        y_pred, _ = predict(model, x, batch_size)
        m = compute_metrics(y_test, y_pred)
        rows.append(
            {
                "family": family,
                "condition": label,
                "accuracy": m["accuracy"],
                "precision_macro": m["precision_macro"],
                "recall_macro": m["recall_macro"],
                "f1_macro": m["f1_macro"],
            }
        )
    return pd.DataFrame(rows)


def example_conditions(x_test, index=0, conditions=None, seed=0):
    """Return [(label, uint8 image)] for one test image under every
    condition."""
    conditions = conditions or DEFAULT_CONDITIONS
    return [
        (label, fn(x_test[index], seed + index)) for _, label, fn in conditions
    ]


# Settings and functions copied from the custom CNN notebook. They work on
# float images scaled 0 to 1, in batches of 32 taken in test_split.csv order,
# with noise seed 42.
BRIGHTNESS_FACTOR = 0.5
MOTION_BLUR_SIZE = 9
NOISE_STD = 0.1
TEAM_SEED = 42
TEAM_BATCH_SIZE = 32


def reduce_brightness(images):
    """Multiply by BRIGHTNESS_FACTOR and clip to 0 to 1."""
    return tf.clip_by_value(images * BRIGHTNESS_FACTOR, 0.0, 1.0)


def apply_motion_blur(images):
    """Horizontal line blur of MOTION_BLUR_SIZE pixels, applied to each color
    channel."""
    kernel = np.zeros((MOTION_BLUR_SIZE, MOTION_BLUR_SIZE), dtype=np.float32)
    kernel[MOTION_BLUR_SIZE // 2, :] = 1.0 / MOTION_BLUR_SIZE
    kernel = tf.constant(kernel[:, :, None, None])
    kernel = tf.tile(kernel, [1, 1, 3, 1])
    return tf.nn.depthwise_conv2d(
        images, kernel, strides=[1, 1, 1, 1], padding="SAME"
    )


def add_gaussian_noise(images, batch_index):
    """Add noise with standard deviation NOISE_STD.

    The seed depends on the batch index.
    """
    noise = tf.random.stateless_normal(
        shape=tf.shape(images),
        seed=tf.stack([tf.cast(TEAM_SEED, tf.int64), batch_index]),
        mean=0.0,
        stddev=NOISE_STD,
    )
    return tf.clip_by_value(images + noise, 0.0, 1.0)


TEAM_CONDITIONS = [
    ("clean", "Clean Images"),
    ("lighting", "Reduced Brightness"),
    ("motion blur", "Motion Blur"),
    ("noise", "Gaussian Noise"),
]


def team_condition_batches(x, family):
    """Yield the changed images for one condition, as float arrays on the 0 to
    255 scale.

    The model scales pixels by 1/255 as its first step, so multiplying back by
    255 gives it the same 0 to 1 values the custom CNN received.
    """
    for index in range(0, len(x), TEAM_BATCH_SIZE):
        stop = index + TEAM_BATCH_SIZE
        images = tf.constant(x[index:stop].astype("float32") / 255.0)
        if family == "lighting":
            images = reduce_brightness(images)
        elif family == "motion blur":
            images = apply_motion_blur(images)
        elif family == "noise":
            images = add_gaussian_noise(
                images, tf.constant(index // TEAM_BATCH_SIZE, tf.int64)
            )
        yield (images * 255.0).numpy()


def evaluate_team_robustness(model, x_test, y_test):
    """Score the model under the same four conditions as the custom CNN
    notebook."""
    rows = []
    for family, label in TEAM_CONDITIONS:
        preds = [
            model.predict(batch, verbose=0).argmax(axis=1)
            for batch in team_condition_batches(x_test, family)
        ]
        m = compute_metrics(y_test, np.concatenate(preds))
        rows.append(
            {
                "family": family,
                "condition": label,
                "accuracy": m["accuracy"],
                "precision_macro": m["precision_macro"],
                "recall_macro": m["recall_macro"],
                "f1_macro": m["f1_macro"],
            }
        )
    return pd.DataFrame(rows)
