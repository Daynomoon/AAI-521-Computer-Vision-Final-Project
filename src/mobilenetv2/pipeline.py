"""Hyperparameter search and the final train and evaluate run."""

import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tensorflow import keras

from .gtsrb import class_names_for
from .metrics import compute_metrics, get_confusion_matrix, per_class_report
from .model import build_mobilenetv2, count_parameters
from .plots import (
    plot_conditions,
    plot_confusion_matrix,
    plot_curves,
    plot_per_class_f1,
    plot_predictions,
    plot_robustness,
    plot_tuning,
)
from .robustness import (
    evaluate_robustness,
    evaluate_team_robustness,
    example_conditions,
)
from .train import predict, train_model


def img_size_of(data):
    return tuple(data["x_train"].shape[1:3])


def tune(
    data,
    out_dir,
    lrs=(1e-3, 1e-4),
    blocks=(0, 7, -1),
    dropouts=(0.2, 0.5),
    batch_size=64,
    epochs=5,
    warmup_epochs=1,
    max_trials=None,
    seed=0,
    pretrained=True,
):
    """Try every combination of lr, trainable blocks, and dropout on the
    validation set.

    data comes from data.load_dataset. Returns (results DataFrame sorted by
    val_f1, best params dict).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = list(itertools.product(lrs, blocks, dropouts))
    if max_trials:
        grid = grid[:max_trials]

    rows = []
    for i, (lr, tb, drop) in enumerate(grid, 1):
        print(
            f"trial {i}/{len(grid)}: lr {lr:g}, "
            f"trainable blocks {tb}, dropout {drop:g}"
        )
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        model = build_mobilenetv2(
            data["num_classes"], img_size_of(data), drop, pretrained, tb
        )
        t0 = time.time()
        _, hist = train_model(
            model,
            data,
            epochs=epochs,
            lr=lr,
            trainable_blocks=tb,
            warmup_epochs=warmup_epochs,
            batch_size=batch_size,
            patience=epochs,
            verbose=0,
        )
        best = max(hist, key=lambda h: h["val_f1"])
        rows.append(
            {
                "lr": lr,
                "trainable_blocks": tb,
                "dropout": drop,
                "batch_size": batch_size,
                "best_epoch": best["epoch"],
                "val_acc": best["val_acc"],
                "val_f1": best["val_f1"],
                "val_loss": best["val_loss"],
                "seconds": time.time() - t0,
            }
        )
        print(f"  val acc {best['val_acc']:.4f}  val f1 {best['val_f1']:.4f}")

    results = (
        pd.DataFrame(rows)
        .sort_values("val_f1", ascending=False)
        .reset_index(drop=True)
    )
    results.to_csv(out_dir / "tuning_results.csv", index=False)
    plot_tuning(results, out_dir / "tuning_trials.png")
    top = results.iloc[0]
    best_params = {
        "lr": float(top.lr),
        "trainable_blocks": int(top.trainable_blocks),
        "dropout": float(top.dropout),
        "batch_size": int(top.batch_size),
    }
    with open(out_dir / "best_params.json", "w") as f:
        json.dump(best_params, f, indent=2)
    return results, best_params


def final_run(
    data,
    out_dir,
    params,
    epochs=30,
    patience=5,
    warmup_epochs=2,
    seed=0,
    pretrained=True,
    ckpt_path=None,
):
    """Train with the chosen settings, then score on the test set and the
    robustness tests."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    classes = class_names_for(data["num_classes"])
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = build_mobilenetv2(
        data["num_classes"],
        img_size_of(data),
        params["dropout"],
        pretrained,
        params["trainable_blocks"],
    )
    t0 = time.time()
    model, history = train_model(
        model,
        data,
        epochs=epochs,
        lr=params["lr"],
        trainable_blocks=params["trainable_blocks"],
        warmup_epochs=warmup_epochs,
        batch_size=params["batch_size"],
        patience=patience,
    )
    train_seconds = time.time() - t0
    total, trainable = count_parameters(model)
    if ckpt_path:
        Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
        model.save(ckpt_path)

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    plot_curves(history, out_dir / "training_curves.png")

    # Test set
    x_test, y_test = data["x_test"], data["y_test"]
    t1 = time.time()
    y_pred, probs = predict(model, x_test)
    ms_per_image = (time.time() - t1) / len(y_test) * 1000
    test_loss = float(
        -np.log(
            np.clip(probs[np.arange(len(y_test)), y_test], 1e-12, 1)
        ).mean()
    )
    metrics = compute_metrics(y_test, y_pred)
    metrics.update(
        {
            "test_loss": test_loss,
            "n_test": int(len(y_test)),
            "total_params": total,
            "trainable_params": trainable,
            "epochs_run": len(history),
            "best_epoch": max(history, key=lambda h: h["val_f1"])["epoch"],
            "train_seconds": train_seconds,
            "ms_per_image": ms_per_image,
            "image_size": list(img_size_of(data)),
            "params": params,
        }
    )
    with open(out_dir / "test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    report = per_class_report(y_test, y_pred, classes)
    pd.DataFrame(report).T.to_csv(out_dir / "per_class_report.csv")
    cm = get_confusion_matrix(y_test, y_pred, len(classes))
    plot_confusion_matrix(cm, classes, out_dir / "confusion_matrix.png")
    plot_per_class_f1(report, classes, out_dir / "per_class_f1.png")
    plot_predictions(
        x_test, y_test, y_pred, classes, out_dir / "sample_predictions.png"
    )
    plot_predictions(
        x_test,
        y_test,
        y_pred,
        classes,
        out_dir / "misclassified.png",
        wrong_only=True,
    )

    # Robustness. The team tests match the custom CNN notebook.
    # The sweep tries more levels.
    robust = evaluate_team_robustness(model, x_test, y_test)
    robust.to_csv(out_dir / "robustness_results.csv", index=False)
    plot_robustness(robust, out_dir / "robustness.png")
    sweep = evaluate_robustness(model, x_test, y_test, seed=seed)
    sweep.to_csv(out_dir / "robustness_sweep.csv", index=False)
    plot_robustness(sweep, out_dir / "robustness_sweep.png")
    plot_conditions(
        example_conditions(x_test), out_dir / "robustness_examples.png"
    )
    return model, history, metrics, robust
