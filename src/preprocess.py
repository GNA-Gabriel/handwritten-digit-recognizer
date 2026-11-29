"""Data loading and preprocessing for the handwritten digit recognizer."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "digit_cnn.keras"
ASSETS_DIR = ROOT / "assets"

IMG_SIZE = 28
NUM_CLASSES = 10


def load_data(val_fraction=0.1, seed=42):
    """Load MNIST and return train / validation / test splits.

    Pixels are scaled to [0, 1] and images get a channel dimension, so every
    image has shape (28, 28, 1). Labels stay as integers 0-9.
    """
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)

    # Shuffle once (fixed seed so runs are repeatable), then hold out a
    # validation set from the training data.
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x_train))
    x_train, y_train = x_train[order], y_train[order]

    n_val = int(len(x_train) * val_fraction)
    x_val, y_val = x_train[:n_val], y_train[:n_val]
    x_train, y_train = x_train[n_val:], y_train[n_val:]

    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def preprocess_image(path):
    """Turn a photo or drawing of one digit into a model-ready array.

    MNIST digits are white, thick-stroked, scaled to fit a 20x20 box and
    centered (by center of mass) in a 28x28 black image. Photos of real
    handwriting look very different: ruled lines, uneven lighting, a thin pen
    stroke. This function cleans all of that up:

      1. Flatten the lighting and pick out the ink (ignoring ruled lines).
      2. Keep only the digit's strokes, dropping specks of dust.
      3. Thicken the strokes to MNIST-like thickness.
      4. Scale to 20 px, place in 28x28, and center by center of mass.

    Returns an array of shape (1, 28, 28, 1) with values in [0, 1].
    """
    img = Image.open(path).convert("L")

    # Photos are huge; shrinking them first makes everything faster and
    # smooths out camera noise.
    img.thumbnail((800, 800), Image.LANCZOS)
    gray = np.asarray(img, dtype="float32")

    # Flatten uneven lighting: compare every pixel with the paper around it.
    # Ink is much darker than its surroundings; ruled lines only slightly.
    background = ndimage.gaussian_filter(gray, sigma=max(gray.shape) / 25)
    darker = ndimage.gaussian_filter(np.clip(background - gray, 0, None), 1)
    lighter = ndimage.gaussian_filter(np.clip(gray - background, 0, None), 1)

    # Dark ink on light paper is the usual case. If the picture is the other
    # way round (white chalk on a board, a white-on-black drawing), the
    # "lighter" map is the strong one, so use that instead.
    darkness = darker if darker.max() >= lighter.max() else lighter

    top = darkness.max()
    if top < 10:
        raise ValueError(f"No digit found in {path}. Is the image blank?")
    ink = darkness > 0.45 * top

    # Keep the digit's strokes and drop small specks.
    labels, count = ndimage.label(ink, structure=np.ones((3, 3)))
    if count == 0:
        raise ValueError(f"No digit found in {path}. Is the image blank?")
    ids = np.arange(1, count + 1)
    sizes = ndimage.sum(ink, labels, index=ids)

    # Dark things touching the edge of the photo (a table edge, a shadow, a
    # finger) are not the digit. Ignore them unless nothing else is left.
    edge_ids = np.unique(
        np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    )
    inside = ~np.isin(ids, edge_ids)
    if inside.any():
        sizes = np.where(inside, sizes, 0)

    keep = ids[sizes >= 0.15 * sizes.max()]
    ink = np.isin(labels, keep)

    # Crop to the digit.
    rows = np.where(ink.any(axis=1))[0]
    cols = np.where(ink.any(axis=0))[0]
    ink = ink[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]

    # A pen line is far thinner than an MNIST stroke (about 12% of the
    # digit's height). Thicken it so the model sees familiar-looking strokes.
    h, w = ink.shape
    longest = max(h, w)
    radius = max(1, round(0.05 * longest))
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    disk = (xx**2 + yy**2) <= radius**2
    thick = ndimage.binary_dilation(ink, structure=disk)

    # Pad so the thickened edges aren't cut off, then scale the longest
    # side to 20 px.
    thick = np.pad(thick, radius)
    digit = Image.fromarray((thick * 255).astype("uint8"))
    scale = 20.0 / max(digit.size)
    new_w = max(1, round(digit.size[0] * scale))
    new_h = max(1, round(digit.size[1] * scale))
    digit = digit.resize((new_w, new_h), Image.LANCZOS)

    canvas = Image.new("L", (IMG_SIZE, IMG_SIZE), 0)
    canvas.paste(digit, ((IMG_SIZE - new_w) // 2, (IMG_SIZE - new_h) // 2))
    out = np.asarray(canvas, dtype="float32") / 255.0

    # MNIST digits are centered by center of mass, so do the same.
    cy, cx = ndimage.center_of_mass(out)
    out = ndimage.shift(
        out, (IMG_SIZE / 2 - cy - 0.5, IMG_SIZE / 2 - cx - 0.5), order=1
    )
    out = np.clip(out, 0.0, 1.0)

    return out.reshape(1, IMG_SIZE, IMG_SIZE, 1)
