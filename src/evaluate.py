"""Evaluate the trained model on the MNIST test set.

Prints accuracy and a per-digit report, and saves a confusion matrix and a
grid of misclassified digits to the assets/ folder.

Usage:
    python src/evaluate.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras

from preprocess import ASSETS_DIR, MODEL_PATH, load_data


def plot_confusion_matrix(cm, out_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("Predicted digit")
    ax.set_ylabel("True digit")
    ax.set_title("Confusion matrix (test set)")

    threshold = cm.max() / 2
    for i in range(10):
        for j in range(10):
            ax.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center",
                fontsize=8,
                color="white" if cm[i, j] > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_misclassified(x_test, y_true, y_pred, out_path, max_images=25):
    wrong = np.where(y_true != y_pred)[0][:max_images]
    if len(wrong) == 0:
        print("No misclassified images to plot.")
        return

    cols = 5
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2.2))
    axes = np.atleast_1d(axes).ravel()

    for ax in axes:
        ax.axis("off")
    for ax, idx in zip(axes, wrong):
        ax.imshow(x_test[idx].squeeze(), cmap="gray")
        ax.set_title(f"true {y_true[idx]}, pred {y_pred[idx]}", fontsize=9)

    fig.suptitle("Misclassified test images")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    if not MODEL_PATH.exists():
        raise SystemExit(f"No trained model at {MODEL_PATH}. Run src/train.py first.")

    model = keras.models.load_model(MODEL_PATH)
    _, _, (x_test, y_test) = load_data()

    probs = model.predict(x_test, verbose=0)
    y_pred = probs.argmax(axis=1)

    accuracy = (y_pred == y_test).mean()
    print(f"Test accuracy: {accuracy:.4f}  ({(y_pred != y_test).sum()} errors out of {len(y_test)})\n")
    print(classification_report(y_test, y_pred, digits=4))

    cm = confusion_matrix(y_test, y_pred)

    # Which digit pairs get mixed up most often?
    off_diag = cm.copy()
    np.fill_diagonal(off_diag, 0)
    print("Most common mix-ups (true -> predicted):")
    shown = 0
    for flat_idx in np.argsort(off_diag, axis=None)[::-1][:5]:
        true_digit, pred_digit = np.unravel_index(flat_idx, off_diag.shape)
        count = off_diag[true_digit, pred_digit]
        if count > 0:
            print(f"  {true_digit} -> {pred_digit}: {count} times")
            shown += 1
    if shown == 0:
        print("  none")

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(cm, ASSETS_DIR / "confusion_matrix.png")
    plot_misclassified(x_test, y_test, y_pred, ASSETS_DIR / "misclassified.png")
    print(f"\nSaved plots to {ASSETS_DIR}")


if __name__ == "__main__":
    main()
