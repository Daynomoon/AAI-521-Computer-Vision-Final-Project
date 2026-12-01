"""Load GTSRB images into memory as uint8 arrays.

Images are decoded once and resized to img_size. Each split is one array of
shape (N, H, W, 3) with pixel values 0 to 255. The model does its own scaling
(see model.py), so these arrays go straight into model.fit and model.predict.
"""

from pathlib import Path

import numpy as np
import tensorflow as tf

from .gtsrb import IMG_SIZE, SEED, load_splits


def load_images(data_dir, df, img_size=IMG_SIZE, batch_size=512):
    """Read every image listed in df["Path"].

    Returns a uint8 array (N, H, W, 3).
    """
    data_dir = Path(data_dir)
    paths = [str(data_dir / p) for p in df["Path"]]

    def read(path):
        image = tf.io.decode_image(
            tf.io.read_file(path), channels=3, expand_animations=False
        )
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, img_size)
        return tf.cast(tf.round(image), tf.uint8)

    ds = tf.data.Dataset.from_tensor_slices(paths).map(
        read, num_parallel_calls=tf.data.AUTOTUNE
    )
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    out = np.empty((len(paths), *img_size, 3), dtype=np.uint8)
    i = 0
    for batch in ds:
        stop = i + len(batch)
        out[i:stop] = batch.numpy()
        i = stop
    return out


def load_dataset(
    data_dir, splits_dir=None, img_size=IMG_SIZE, limit=None, seed=SEED
):
    """Load train, validation, and test images and labels.

    limit keeps a random sample of that many images per split, for quick
    checks. Returns a dict with x_train, y_train, x_val, y_val, x_test, y_test,
    num_classes.
    """
    frames = dict(
        zip(("train", "val", "test"), load_splits(data_dir, splits_dir, seed))
    )
    data = {}
    for name, df in frames.items():
        if limit and len(df) > limit:
            df = df.sample(n=limit, random_state=seed).reset_index(drop=True)
        data[f"x_{name}"] = load_images(data_dir, df, img_size)
        data[f"y_{name}"] = df["ClassId"].to_numpy(dtype="int64")
    data["num_classes"] = int(max(data[f"y_{n}"].max() for n in frames)) + 1
    return data
