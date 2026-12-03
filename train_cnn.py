# train_cnn.py
# Loads the preprocessed dataset (from preprocess_dataset.py) and trains a
# small CNN to classify in-air handwritten digits from radar range-time maps.
#
# Run this AFTER preprocess_dataset.py has produced digits_dataset.npz.
# Requires: tensorflow  (pip install tensorflow)

import pathlib
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# ---------------- SETTINGS ----------------
DATA_FILE = pathlib.Path("digits_dataset.npz")
MODEL_OUT = pathlib.Path("digit_cnn_model.keras")
INPUT_SHAPE = (70, 105, 1)     # (frames, range points, channels) - must match preprocess_dataset.py
NUM_CLASSES = 10
EPOCHS = 30
BATCH_SIZE = 8                  # small default - bump this up once you have a bigger dataset
# -------------------------------------------


def build_model():
    """
    A small CNN suited to a modest dataset size. Two conv blocks keep the
    parameter count low so it doesn't overfit immediately on limited data;
    scale this up once you have a larger dataset (hundreds+ samples per digit).
    """
    model = models.Sequential([
        layers.Input(shape=INPUT_SHAPE),

        layers.Conv2D(16, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.4),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"'{DATA_FILE}' not found. Run preprocess_dataset.py first."
        )

    print("Loading preprocessed dataset...")
    data = np.load(DATA_FILE)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    print(f"  Train: {X_train.shape[0]} samples  |  Val: {X_val.shape[0]} samples")

    model = build_model()
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=15, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4
        ),
    ]

    print("\nTraining...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
    )

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"\nFinal validation accuracy: {val_acc:.2%}")

    model.save(MODEL_OUT)
    print(f"Model saved to '{MODEL_OUT}'")


if __name__ == "__main__":
    main()
