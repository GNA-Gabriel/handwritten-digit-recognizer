"""Predict the digit in an image of your own handwriting.

Usage:
    python src/predict.py --image path/to/digit.png

Tips for a good photo or scan: one digit, dark pen on plain white paper,
good lighting, digit fills most of the picture.
"""

import argparse

import numpy as np
from tensorflow import keras

from preprocess import MODEL_PATH, preprocess_image


def main():
    parser = argparse.ArgumentParser(description="Predict a handwritten digit.")
    parser.add_argument("--image", required=True, help="path to an image of one digit")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise SystemExit(f"No trained model at {MODEL_PATH}. Run src/train.py first.")

    model = keras.models.load_model(MODEL_PATH)
    x = preprocess_image(args.image)
    probs = model.predict(x, verbose=0)[0]

    best = int(np.argmax(probs))
    print(f"Predicted digit: {best}  (confidence {probs[best] * 100:.1f}%)")

    print("Top 3 guesses:")
    for digit in np.argsort(probs)[::-1][:3]:
        print(f"  {digit}: {probs[digit] * 100:.1f}%")


if __name__ == "__main__":
    main()
