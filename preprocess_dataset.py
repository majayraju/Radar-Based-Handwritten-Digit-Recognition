# preprocess_dataset.py
# Loads captured digit samples from dataset/<digit>/*.npy, normalizes them,
# and saves a single train-ready .npz file for the CNN training script.
#
# Run this AFTER you've collected samples with capture_digit_data.py.
# Requires: numpy, scikit-learn  (pip install numpy scikit-learn)

import pathlib
import numpy as np
from sklearn.model_selection import train_test_split

# ---------------- SETTINGS ----------------
DATASET_DIR = pathlib.Path("dataset")       # same folder capture_digit_data.py writes to
OUTPUT_FILE = pathlib.Path("digits_dataset.npz")
EXPECTED_SHAPE = (70, 105)                 # (frames, range points) - must match capture_digit_data.py
                                             # (70 frames = 3s at ~23.3Hz; 105 = 120 - 15 near-field bins cropped at capture time)
TEST_SIZE = 0.2                             # 20% held out for validation
RANDOM_SEED = 42
# -------------------------------------------


def load_all_samples():
    """Walks dataset/<digit>/*.npy and loads every sample into memory."""
    X, y = [], []
    skipped = 0

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"'{DATASET_DIR}' not found. Run capture_digit_data.py first and "
            f"make sure this script runs from the same folder."
        )

    for digit_dir in sorted(DATASET_DIR.iterdir()):
        if not digit_dir.is_dir():
            continue
        try:
            digit_label = int(digit_dir.name)
        except ValueError:
            continue  # skip any stray non-digit folders

        files = sorted(digit_dir.glob("*.npy"))
        for f in files:
            arr = np.load(f)
            if arr.shape != EXPECTED_SHAPE:
                print(f"  Skipping {f} - unexpected shape {arr.shape} (expected {EXPECTED_SHAPE})")
                skipped += 1
                continue
            X.append(arr)
            y.append(digit_label)

        print(f"Digit {digit_label}: {len(files)} files found")

    if skipped:
        print(f"\nSkipped {skipped} malformed file(s).")

    if len(X) == 0:
        raise RuntimeError("No valid samples found. Collect some data first.")

    return np.stack(X, axis=0), np.array(y, dtype=np.int64)


def prepare_sample(x):
    """
    Turns ONE raw (frames, range_points) capture into the CNN input.
    Used by BOTH training (below) and the live UI, so they always match.

    1) Remove the static background: subtract each range point's average over
       time. What's left is only what CHANGES - i.e. your moving hand.
    2) Min-max scale to [0, 1] so signal strength / distance differences
       between sessions don't matter.
    """
    x = x.astype(np.float32)
    x = x - x.mean(axis=0, keepdims=True)           # per-range-point mean over time
    mn, mx = x.min(), x.max()
    rng = mx - mn if mx != mn else 1.0              # avoid divide-by-zero on flat samples
    return (x - mn) / rng


def normalize(X):
    """Applies prepare_sample() to every sample in X."""
    return np.stack([prepare_sample(x) for x in X], axis=0)


def main():
    print("Loading samples...\n")
    X, y = load_all_samples()
    print(f"\nTotal samples loaded: {len(X)}  |  Shape per sample: {X.shape[1:]}")

    counts = {d: int((y == d).sum()) for d in sorted(set(y.tolist()))}
    print(f"Samples per digit: {counts}")

    low_digits = [d for d, c in counts.items() if c < 5]
    if low_digits:
        print(
            f"\nWarning: digit(s) {low_digits} have fewer than 5 samples. "
            f"The CNN will struggle to learn these until you collect more."
        )

    print("\nRemoving background + normalizing...")
    X = normalize(X)

    # Add a channel dimension: (N, 70, 105) -> (N, 70, 105, 1) for CNN input
    X = X[..., np.newaxis]

    print("Splitting into train/validation sets...")
    try:
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
        )
    except ValueError:
        # stratify fails if any class has too few samples to split - fall back to a plain split
        print("  (Too few samples per class to stratify - using a plain random split instead.)")
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED
        )

    np.savez_compressed(
        OUTPUT_FILE,
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
    )
    print(f"\nSaved preprocessed dataset to '{OUTPUT_FILE}'")
    print(f"  Train: {X_train.shape[0]} samples")
    print(f"  Val:   {X_val.shape[0]} samples")


if __name__ == "__main__":
    main()
