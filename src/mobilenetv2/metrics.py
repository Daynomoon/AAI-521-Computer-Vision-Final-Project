"""Classification metrics shared by every model in the project.

Dina can import this file so both models are scored the same way. Inputs are
integer class ids, so nothing here depends on a deep learning library.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def compute_metrics(y_true, y_pred):
    """Accuracy plus macro and weighted precision, recall, and F1."""
    out = {"accuracy": float(accuracy_score(y_true, y_pred))}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, average=avg, zero_division=0
        )
        out[f"precision_{avg}"] = float(p)
        out[f"recall_{avg}"] = float(r)
        out[f"f1_{avg}"] = float(f)
    return out


def per_class_report(y_true, y_pred, class_names):
    """Per class precision, recall, F1, and support as a dict of dicts."""
    return classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )


def get_confusion_matrix(y_true, y_pred, num_classes):
    """Rows are the true class, columns are the predicted class."""
    return confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))


def normalize_rows(cm):
    """Divide each row by its total so a row shows recall per class."""
    cm = np.asarray(cm, dtype=float)
    totals = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, totals, out=np.zeros_like(cm), where=totals > 0)
