"""Tests for the Christina code.

They build a small made-up copy of the GTSRB folder layout (Train.csv,
Test.csv, Train/<class>/<class>_<sequence>_<frame>.png, Test/<n>.png) and use
random weights, so they run on CPU with no download. They check that the code
works, not model quality.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mobilenetv2.data import load_dataset  # noqa: E402
from mobilenetv2.gtsrb import (
    get_sequence_id,
    load_splits,
    make_splits,
)  # noqa: E402
from mobilenetv2.metrics import (
    compute_metrics,
    get_confusion_matrix,
    normalize_rows,
)  # noqa: E402
from mobilenetv2.model import (
    build_mobilenetv2,
    count_parameters,
    set_trainable,
)  # noqa: E402
from mobilenetv2.perturbations import (
    change_brightness,
    gaussian_noise,
    motion_blur,
)  # noqa: E402
from mobilenetv2.pipeline import final_run, tune  # noqa: E402

SIZE = (32, 32)
N_CLASSES, N_SEQ, N_FRAMES, N_TEST = 4, 6, 4, 24
COLORS = [(200, 40, 40), (40, 200, 40), (40, 40, 200), (200, 200, 40)]


@pytest.fixture(scope="module")
def gtsrb_dir(tmp_path_factory):
    """A tiny GTSRB look-alike: 4 classes, 6 sequences of 4 frames each, 24
    test images."""
    root = tmp_path_factory.mktemp("gtsrb")
    rng = np.random.default_rng(0)

    def save(path, color):
        arr = np.clip(np.array(color) + rng.normal(0, 25, (40, 40, 3)), 0, 255)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr.astype(np.uint8)).save(path)

    rows = []
    for c in range(N_CLASSES):
        for s in range(N_SEQ):
            for f in range(N_FRAMES):
                rel = f"Train/{c}/{c:05d}_{s:05d}_{f:05d}.png"
                save(root / rel, COLORS[c])
                rows.append(
                    {"Width": 40, "Height": 40, "ClassId": c, "Path": rel}
                )
    pd.DataFrame(rows).to_csv(root / "Train.csv", index=False)
    rows = []
    for i in range(N_TEST):
        c = i % N_CLASSES
        rel = f"Test/{i:05d}.png"
        save(root / rel, COLORS[c])
        rows.append({"Width": 40, "Height": 40, "ClassId": c, "Path": rel})
    pd.DataFrame(rows).to_csv(root / "Test.csv", index=False)
    return root


@pytest.fixture(scope="module")
def data(gtsrb_dir):
    return load_dataset(gtsrb_dir, img_size=SIZE)


@pytest.fixture
def img():
    return np.random.default_rng(1).integers(
        0, 256, (64, 64, 3), dtype=np.uint8
    )


def test_sequence_id_drops_frame_number():
    assert (
        get_sequence_id("Train/20/00020_00003_00007.png")
        == "Train/20/00020_00003"
    )


def test_split_keeps_sequences_together(gtsrb_dir):
    train_df = pd.read_csv(gtsrb_dir / "Train.csv")
    train, val = make_splits(train_df)
    assert len(train) + len(val) == len(train_df)
    assert not set(train["Path"].map(get_sequence_id)) & set(
        val["Path"].map(get_sequence_id)
    )
    assert (
        set(train["ClassId"]) == set(val["ClassId"]) == set(range(N_CLASSES))
    )
    again, _ = make_splits(train_df)
    assert (
        train["Path"].tolist() == again["Path"].tolist()
    )  # same seed, same split


def test_saved_split_csvs_are_used(gtsrb_dir, tmp_path):
    train_df = pd.read_csv(gtsrb_dir / "Train.csv")
    train, val = make_splits(train_df)
    test_df = pd.read_csv(gtsrb_dir / "Test.csv")
    train.head(5).to_csv(tmp_path / "train_split.csv", index=False)
    val.head(3).to_csv(tmp_path / "val_split.csv", index=False)
    test_df.head(2).to_csv(tmp_path / "test_split.csv", index=False)
    a, b, c = load_splits(gtsrb_dir, tmp_path)
    assert (len(a), len(b), len(c)) == (5, 3, 2)


def test_load_dataset_shapes(data):
    assert data["x_train"].shape[1:] == (*SIZE, 3)
    assert data["x_train"].dtype == np.uint8
    assert len(data["x_train"]) == len(data["y_train"])
    assert len(data["x_test"]) == N_TEST
    assert data["num_classes"] == N_CLASSES


def test_perturbations_keep_shape_and_type(img):
    for out in (
        change_brightness(img, 0.5),
        motion_blur(img, 9, 30),
        gaussian_noise(img, 25),
    ):
        assert out.shape == img.shape
        assert out.dtype == np.uint8


def test_brightness_direction(img):
    assert (
        change_brightness(img, 0.5).mean()
        < img.mean()
        < change_brightness(img, 1.5).mean()
    )


def test_motion_blur_smooths(img):
    assert motion_blur(img, 15, 0).std() < img.std()


def test_noise_is_repeatable_and_changes_image(img):
    assert np.array_equal(
        gaussian_noise(img, 25, seed=3), gaussian_noise(img, 25, seed=3)
    )
    assert not np.array_equal(
        gaussian_noise(img, 25, seed=3), gaussian_noise(img, 25, seed=4)
    )
    assert not np.array_equal(gaussian_noise(img, 25), img)


def test_metrics_perfect_and_wrong():
    y = np.array([0, 1, 2, 0, 1, 2])
    assert compute_metrics(y, y)["f1_macro"] == 1.0
    assert compute_metrics(y, (y + 1) % 3)["accuracy"] == 0.0
    cm = get_confusion_matrix(y, y, 3)
    assert np.allclose(normalize_rows(cm).sum(axis=1), 1.0)


def test_model_output_and_freezing():
    model = build_mobilenetv2(
        N_CLASSES, SIZE, pretrained=False, trainable_blocks=0
    )
    out = model.predict(np.zeros((2, *SIZE, 3), dtype=np.uint8), verbose=0)
    assert out.shape == (2, N_CLASSES)
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-4)
    head_only = count_parameters(model)[1]
    assert (
        head_only == 1280 * N_CLASSES + N_CLASSES
    )  # only the Dense layer trains
    set_trainable(model, 7)
    some = count_parameters(model)[1]
    set_trainable(model, -1)
    total, everything = count_parameters(model)
    assert head_only < some < everything
    assert total >= everything


def test_tune_and_final_run(data, tmp_path):
    results, best = tune(
        data,
        tmp_path,
        lrs=(1e-3,),
        blocks=(0, 7),
        dropouts=(0.2,),
        batch_size=16,
        epochs=2,
        warmup_epochs=1,
        pretrained=False,
    )
    assert len(results) == 2
    assert (tmp_path / "best_params.json").exists()
    assert set(best) == {"lr", "trainable_blocks", "dropout", "batch_size"}

    model, history, metrics, robust = final_run(
        data,
        tmp_path,
        {**best, "trainable_blocks": 7},
        epochs=3,
        patience=3,
        warmup_epochs=1,
        pretrained=False,
        ckpt_path=tmp_path / "m.keras",
    )
    assert 1 <= len(history) <= 3
    assert {h["phase"] for h in history} <= {1, 2}
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert len(robust) == 4
    assert len(pd.read_csv(tmp_path / "robustness_sweep.csv")) == 11
    clean = robust.loc[robust["family"] == "clean", "accuracy"].iloc[0]
    assert clean == pytest.approx(
        metrics["accuracy"]
    )  # same images, same preprocessing
    for name in (
        "history.csv",
        "training_curves.png",
        "test_metrics.json",
        "per_class_report.csv",
        "confusion_matrix.png",
        "per_class_f1.png",
        "sample_predictions.png",
        "misclassified.png",
        "robustness_results.csv",
        "robustness.png",
        "robustness_sweep.csv",
        "robustness_sweep.png",
        "robustness_examples.png",
        "tuning_results.csv",
        "tuning_trials.png",
        "m.keras",
    ):
        assert (tmp_path / name).exists(), name


def test_team_degradations_match_custom_cnn_settings():
    from mobilenetv2.robustness import team_condition_batches

    x = np.random.default_rng(0).integers(
        0, 256, (40, 16, 16, 3), dtype=np.uint8
    )
    clean = np.concatenate(list(team_condition_batches(x, "clean")))
    dark = np.concatenate(list(team_condition_batches(x, "lighting")))
    blur = np.concatenate(list(team_condition_batches(x, "motion blur")))
    noise_a = np.concatenate(list(team_condition_batches(x, "noise")))
    noise_b = np.concatenate(list(team_condition_batches(x, "noise")))
    assert clean.shape == dark.shape == blur.shape == noise_a.shape == x.shape
    np.testing.assert_allclose(
        dark, x * 0.5, atol=1e-3
    )  # brightness factor 0.5
    assert blur.std() < clean.std()  # blur smooths the image
    np.testing.assert_array_equal(noise_a, noise_b)  # fixed seed, repeatable
