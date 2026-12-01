"""Figures for the report.

Every function saves a PNG and returns its path.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

from .metrics import normalize_rows  # noqa: E402


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_curves(history, path):
    """Loss and accuracy for train and validation by epoch.

    A dashed line marks the start of fine-tuning when the run had a warm-up
    phase.
    """
    epochs = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    ax[0].plot(epochs, [h["val_loss"] for h in history], label="validation")
    ax[0].set(title="Loss", xlabel="Epoch", ylabel="Cross entropy")
    ax[1].plot(epochs, [h["train_acc"] for h in history], label="train")
    ax[1].plot(epochs, [h["val_acc"] for h in history], label="validation")
    ax[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    switch = [h["epoch"] for h in history if h.get("phase") == 2]
    for a in ax:
        if switch:
            a.axvline(
                switch[0] - 0.5,
                color="gray",
                linestyle="--",
                linewidth=1,
                label="fine-tuning starts",
            )
        a.legend()
        a.grid(alpha=0.3)
    return _save(fig, path)


def plot_confusion_matrix(cm, class_names, path, normalize=True):
    data = normalize_rows(cm) if normalize else cm
    n = len(class_names)
    size = min(16, max(5, 0.35 * n))
    fig, ax = plt.subplots(figsize=(size + 1, size))
    sns.heatmap(
        data,
        annot=n <= 15,
        fmt=".2f" if normalize else "d",
        cmap="Blues",
        xticklabels=(
            [c.split(" ")[0] for c in class_names] if n > 15 else class_names
        ),
        yticklabels=(
            [c.split(" ")[0] for c in class_names] if n > 15 else class_names
        ),
        ax=ax,
        cbar_kws={"label": "Share of true class" if normalize else "Count"},
    )
    ax.set(
        title="Confusion matrix (row = true class)",
        xlabel="Predicted class",
        ylabel="True class",
    )
    plt.setp(ax.get_xticklabels(), rotation=90, fontsize=7)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=7)
    return _save(fig, path)


def plot_per_class_f1(report, class_names, path):
    """Bar chart of F1 for each class, lowest first."""
    f1 = np.array([report[c]["f1-score"] for c in class_names])
    order = np.argsort(f1)
    fig, ax = plt.subplots(figsize=(8, max(4, 0.25 * len(class_names))))
    ax.barh([class_names[i] for i in order], f1[order], color="tab:blue")
    ax.set(title="F1 score by class (test set)", xlabel="F1", xlim=(0, 1.02))
    ax.tick_params(axis="y", labelsize=7)
    return _save(fig, path)


def plot_robustness(df, path, metric="accuracy"):
    """Bar chart of one metric for every condition, colored by family."""
    fig, ax = plt.subplots(figsize=(11, 4.5))
    palette = dict(zip(df["family"].unique(), sns.color_palette("deep")))
    ax.bar(
        df["condition"], df[metric], color=[palette[f] for f in df["family"]]
    )
    clean = df.loc[df["family"] == "clean", metric]
    if len(clean):
        ax.axhline(
            clean.iloc[0],
            color="black",
            linestyle="--",
            linewidth=1,
            label="clean",
        )
    ax.set(
        title=f"Test {metric} under image changes",
        ylabel=metric,
        ylim=(0, 1.02),
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.legend()
    return _save(fig, path)


def plot_tuning(results, path):
    """Validation F1 for each hyperparameter trial, best on the left."""
    results = results.sort_values("val_f1", ascending=False).reset_index(
        drop=True
    )
    labels = [
        f"lr {r.lr:g}\nblocks {r.trainable_blocks}\ndrop {r.dropout:g}"
        for r in results.itertuples()
    ]
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(results)), 4.5))
    ax.bar(range(len(results)), results["val_f1"], color="tab:blue")
    ax.set_xticks(range(len(results)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set(
        title="Hyperparameter trials (validation macro F1)", ylabel="Macro F1"
    )
    return _save(fig, path)


def _short_name(class_names, class_id):
    """Shorten a class name so it fits above an image."""
    return class_names[class_id][:26]


def plot_predictions(
    x, y_true, y_pred, class_names, path, n=12, wrong_only=False
):
    """Grid of test images with true and predicted labels.

    Green is right, red is wrong.
    """
    idx = np.arange(len(y_true))
    if wrong_only:
        idx = idx[y_true != y_pred]
    idx = idx[:n]
    cols = 4
    rows = int(np.ceil(max(len(idx), 1) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes, idx):
        ax.imshow(x[i])
        ax.set_title(
            f"true: {_short_name(class_names, y_true[i])}\n"
            f"pred: {_short_name(class_names, y_pred[i])}",
            fontsize=7,
            color="green" if y_true[i] == y_pred[i] else "red",
        )
    return _save(fig, path)


def plot_conditions(examples, path):
    """Show one image under every robustness condition."""
    cols = 4
    rows = int(np.ceil(len(examples) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (label, arr) in zip(axes, examples):
        ax.imshow(arr)
        ax.set_title(label, fontsize=9)
    return _save(fig, path)
