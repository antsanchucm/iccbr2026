"""
MNIST dataset loading and analysis utilities.
"""

import numpy as np
import keras


def load_mnist(
    normalize: bool = True,
    flatten: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load MNIST. Keras caches the dataset in ~/.keras/datasets/ on first call.

    Args:
        normalize: Scale pixel values to [0, 1].
        flatten: Return images as 1-D vectors (784,) instead of (28, 28).

    Returns:
        (x_train, y_train, x_test, y_test)
    """
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    # Add channel dimension: (N, 28, 28) → (N, 28, 28, 1)
    x_train = x_train[..., np.newaxis]
    x_test = x_test[..., np.newaxis]

    if normalize:
        x_train = x_train.astype("float32") / 255.0
        x_test = x_test.astype("float32") / 255.0

    if flatten:
        x_train = x_train.reshape(len(x_train), -1)
        x_test = x_test.reshape(len(x_test), -1)

    return x_train, y_train, x_test, y_test


def dataset_summary(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> None:
    """Print a brief summary of the loaded dataset."""
    print("=== MNIST dataset summary ===")
    print(f"  Train images : {x_train.shape}  dtype={x_train.dtype}")
    print(f"  Train labels : {y_train.shape}")
    print(f"  Test  images : {x_test.shape}  dtype={x_test.dtype}")
    print(f"  Test  labels : {y_test.shape}")
    print(f"  Pixel range  : [{x_train.min():.3f}, {x_train.max():.3f}]")
    print()
    print("  Samples per class (train):")
    for digit in range(10):
        count = int((y_train == digit).sum())
        bar = "█" * (count // 500)
        print(f"    {digit}: {count:>5}  {bar}")
