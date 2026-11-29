"""Model definition for the handwritten digit recognizer."""

from tensorflow import keras
from tensorflow.keras import layers

from preprocess import IMG_SIZE, NUM_CLASSES


def build_model(learning_rate=1e-3):
    """Build and compile the CNN described in the README."""
    model = keras.Sequential(
        [
            keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dropout(0.5),
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ],
        name="digit_cnn",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        # Labels are integers 0-9, so we use the "sparse" version of
        # categorical cross-entropy (no one-hot encoding needed).
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    build_model().summary()
