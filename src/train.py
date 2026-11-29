"""Train the digit recognizer and save the model.

Usage:
    python src/train.py
    python src/train.py --epochs 15 --batch-size 64
"""

import argparse
import time

import matplotlib

matplotlib.use("Agg")  # save figures to files; no window needed
import matplotlib.pyplot as plt
from tensorflow import keras

from model import build_model
from preprocess import ASSETS_DIR, MODEL_PATH, load_data


def parse_args():
    parser = argparse.ArgumentParser(description="Train the digit CNN.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def plot_history(history, out_path):
    """Save accuracy and loss curves for the training run."""
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(10, 4))

    ax_acc.plot(history.history["accuracy"], label="train")
    ax_acc.plot(history.history["val_accuracy"], label="validation")
    ax_acc.set_title("Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.legend()

    ax_loss.plot(history.history["loss"], label="train")
    ax_loss.plot(history.history["val_loss"], label="validation")
    ax_loss.set_title("Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    keras.utils.set_random_seed(args.seed)

    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_data(seed=args.seed)
    print(f"Train: {len(x_train)}  Validation: {len(x_val)}  Test: {len(x_test)}")

    model = build_model(learning_rate=args.learning_rate)
    model.summary()

    callbacks = [
        # Stop early if validation accuracy stops improving, and keep the best weights.
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=3, restore_best_weights=True
        ),
    ]

    start = time.time()
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )
    minutes = (time.time() - start) / 60

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    plot_history(history, ASSETS_DIR / "training_curves.png")

    # Numbers to copy into docs/experiment_log.md
    train_acc = history.history["accuracy"][-1]
    best_val_acc = max(history.history["val_accuracy"])
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)

    print("\n--- Results (copy into your experiment log) ---")
    print(f"Epochs run:          {len(history.history['accuracy'])}")
    print(f"Train accuracy:      {train_acc:.4f}")
    print(f"Best val accuracy:   {best_val_acc:.4f}")
    print(f"Test accuracy:       {test_acc:.4f}")
    print(f"Training time:       {minutes:.1f} min")
    print(f"\nModel saved to {MODEL_PATH}")
    print(f"Curves saved to {ASSETS_DIR / 'training_curves.png'}")


if __name__ == "__main__":
    main()
