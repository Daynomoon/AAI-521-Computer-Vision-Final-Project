"""GTSRB constants and the train and validation split.

make_splits copies the split code from Zinah's preprocessing notebook: group
the images by sign sequence, hold out 20 percent of the sequences in each
class, seed 42. Run on the same Train.csv, it gives the same split as her
train_split.csv and val_split.csv, so every model in the project trains and
validates on the same images.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

SEED = 42
IMG_SIZE = (128, 128)
NUM_CLASSES = 43
VAL_FRACTION = 0.20
KAGGLE_ID = "meowmeowmeowmeowmeow/gtsrb-german-traffic-sign"

CLASS_NAMES = [
    "Speed limit (20km/h)",
    "Speed limit (30km/h)",
    "Speed limit (50km/h)",
    "Speed limit (60km/h)",
    "Speed limit (70km/h)",
    "Speed limit (80km/h)",
    "End of speed limit (80km/h)",
    "Speed limit (100km/h)",
    "Speed limit (120km/h)",
    "No passing",
    "No passing for vehicles over 3.5 tons",
    "Right-of-way at next intersection",
    "Priority road",
    "Yield",
    "Stop",
    "No vehicles",
    "Vehicles over 3.5 tons prohibited",
    "No entry",
    "General caution",
    "Dangerous curve to the left",
    "Dangerous curve to the right",
    "Double curve",
    "Bumpy road",
    "Slippery road",
    "Road narrows on the right",
    "Road work",
    "Traffic signals",
    "Pedestrians",
    "Children crossing",
    "Bicycles crossing",
    "Beware of ice/snow",
    "Wild animals crossing",
    "End of all speed and passing limits",
    "Turn right ahead",
    "Turn left ahead",
    "Ahead only",
    "Go straight or right",
    "Go straight or left",
    "Keep right",
    "Keep left",
    "Roundabout mandatory",
    "End of no passing",
    "End of no passing by vehicles over 3.5 tons",
]


def class_names_for(num_classes):
    """Real sign names for the 43 GTSRB classes, plain ids for anything
    else."""
    if num_classes == len(CLASS_NAMES):
        return [f"{i} {name}" for i, name in enumerate(CLASS_NAMES)]
    return [str(i) for i in range(num_classes)]


def get_sequence_id(path):
    """Class folder plus the file name without its frame number."""
    image_path = Path(path)
    return (image_path.parent / image_path.stem.rsplit("_", 1)[0]).as_posix()


def make_splits(train_df, seed=SEED, val_fraction=VAL_FRACTION):
    """Group-aware split inside each class.

    Returns (train_split, val_split).
    """
    train_df = train_df.copy()
    train_df["SequenceId"] = train_df["Path"].apply(get_sequence_id)
    train_parts, val_parts = [], []
    for _, class_df in train_df.groupby("ClassId"):
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=val_fraction, random_state=seed
        )
        train_idx, val_idx = next(
            splitter.split(class_df, groups=class_df["SequenceId"])
        )
        train_parts.append(class_df.iloc[train_idx])
        val_parts.append(class_df.iloc[val_idx])
    train_split = (
        pd.concat(train_parts)
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )
    val_split = (
        pd.concat(val_parts)
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )
    return (
        train_split.drop(columns=["SequenceId"]),
        val_split.drop(columns=["SequenceId"]),
    )


def load_splits(data_dir, splits_dir=None, seed=SEED):
    """Return (train, val, test) DataFrames with Path and ClassId columns.

    If splits_dir holds train_split.csv, val_split.csv, and test_split.csv (the
    files saved by the preprocessing notebook), those are used. Otherwise the
    split is rebuilt from Train.csv with make_splits.
    """
    data_dir = Path(data_dir)
    if splits_dir is not None:
        splits_dir = Path(splits_dir)
        names = ("train_split.csv", "val_split.csv", "test_split.csv")
        if all((splits_dir / n).exists() for n in names):
            return tuple(pd.read_csv(splits_dir / n) for n in names)
    train_df = pd.read_csv(data_dir / "Train.csv")
    test_df = pd.read_csv(data_dir / "Test.csv")
    train_split, val_split = make_splits(train_df, seed)
    return train_split, val_split, test_df
