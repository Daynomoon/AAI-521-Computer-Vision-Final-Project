"""Training and prediction for the Keras model."""

import time

import numpy as np
from tensorflow import keras

from .metrics import compute_metrics
from .model import set_trainable


def predict(model, x, batch_size=128):
    """Return (predicted class ids, probabilities)."""
    probs = model.predict(x, batch_size=batch_size, verbose=0)
    return probs.argmax(axis=1), probs


class BestF1(keras.callbacks.Callback):
    """Track validation macro F1 each epoch, keep the best weights, stop early.

    One instance is shared by every phase of a run. patience is set per phase,
    and None turns early stopping off.
    """

    def __init__(self, x_val, y_val, batch_size=128):
        super().__init__()
        self.x_val, self.y_val, self.batch_size = x_val, y_val, batch_size
        self.patience, self.best, self.best_weights = None, -1.0, None
        self.bad_epochs, self.rows, self.phase, self.stopped = 0, [], 1, False

    def on_epoch_begin(self, epoch, logs=None):
        self._t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        y_pred, _ = predict(self.model, self.x_val, self.batch_size)
        f1 = compute_metrics(self.y_val, y_pred)["f1_macro"]
        self.rows.append(
            {
                "epoch": len(self.rows) + 1,
                "phase": self.phase,
                "train_loss": float(logs["loss"]),
                "train_acc": float(logs["accuracy"]),
                "val_loss": float(logs["val_loss"]),
                "val_acc": float(logs["val_accuracy"]),
                "val_f1": float(f1),
                "seconds": time.time() - self._t0,
            }
        )
        if f1 > self.best:
            self.best, self.bad_epochs = f1, 0
            self.best_weights = self.model.get_weights()
        else:
            self.bad_epochs += 1
            if self.patience and self.bad_epochs >= self.patience:
                self.stopped = True
                self.model.stop_training = True


def compile_model(model, lr, epochs, steps_per_epoch, weight_decay=1e-4):
    schedule = keras.optimizers.schedules.CosineDecay(
        lr, decay_steps=max(1, epochs * steps_per_epoch)
    )
    model.compile(
        optimizer=keras.optimizers.AdamW(
            learning_rate=schedule, weight_decay=weight_decay
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def train_model(
    model,
    data,
    epochs=10,
    lr=1e-3,
    trainable_blocks=0,
    warmup_epochs=2,
    ft_lr_mult=0.1,
    batch_size=64,
    weight_decay=1e-4,
    patience=5,
    verbose=2,
):
    """Fine-tune model and return (model with the best weights, history).

    With trainable_blocks == 0 the head trains alone for all epochs. Otherwise
    there are two phases. Phase 1 trains the head for warmup_epochs with the
    backbone frozen, so random head weights do not damage the pre-trained
    layers. Phase 2 unfreezes the chosen blocks and trains at lr * ft_lr_mult.
    The best epoch is the one with the highest validation macro F1. history is
    a list with one dict per epoch.
    """
    x_tr, y_tr = data["x_train"], data["y_train"]
    steps = int(np.ceil(len(x_tr) / batch_size))
    tracker = BestF1(data["x_val"], data["y_val"], batch_size * 2)

    if trainable_blocks == 0:
        phases = [(0, epochs, lr, patience)]
    else:
        warm = min(warmup_epochs, max(epochs - 1, 0))
        phases = [(0, warm, lr, None)] if warm else []
        phases.append(
            (trainable_blocks, epochs - warm, lr * ft_lr_mult, patience)
        )

    for number, (blocks, n_epochs, phase_lr, phase_patience) in enumerate(
        phases, 1
    ):
        set_trainable(model, blocks)
        compile_model(model, phase_lr, n_epochs, steps, weight_decay)
        tracker.phase, tracker.patience, tracker.bad_epochs = (
            number,
            phase_patience,
            0,
        )
        model.fit(
            x_tr,
            y_tr,
            batch_size=batch_size,
            epochs=n_epochs,
            shuffle=True,
            validation_data=(data["x_val"], data["y_val"]),
            callbacks=[tracker],
            verbose=verbose,
        )
        if tracker.stopped:
            break

    model.set_weights(tracker.best_weights)
    return model, tracker.rows


__all__ = ["BestF1", "compile_model", "predict", "train_model"]
