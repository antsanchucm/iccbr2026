"""
Visual analysis of the MNIST dataset.

Generates three figures saved to images/:
  - mnist_samples.png       : grid of sample images per class
  - mnist_distribution.png  : class distribution bar chart
  - mnist_mean_images.png   : mean ± std image per class

Usage:
    uv run python -m iccbr26.data.analyze_mnist
"""

import numpy as np
import matplotlib.pyplot as plt

from iccbr26.config import IMAGES_DIR
from iccbr26.data.mnist import load_mnist


N_SAMPLES = 8  # samples per class in the grid


def plot_samples(x: np.ndarray, y: np.ndarray) -> None:
    fig, axes = plt.subplots(10, N_SAMPLES, figsize=(N_SAMPLES, 11))
    for digit in range(10):
        indices = np.where(y == digit)[0][:N_SAMPLES]
        for col, idx in enumerate(indices):
            ax = axes[digit, col]
            ax.imshow(x[idx, :, :, 0], cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
        axes[digit, 0].set_ylabel(str(digit), fontsize=10, rotation=0,
                                  labelpad=12, va="center")
    fig.suptitle("MNIST — sample images per class", y=1.01)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "mnist_samples.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved mnist_samples.png")


def plot_distribution(y_train: np.ndarray, y_test: np.ndarray) -> None:
    counts_train = [(y_train == d).sum() for d in range(10)]
    counts_test = [(y_test == d).sum() for d in range(10)]

    x = np.arange(10)
    width = 0.4
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - width / 2, counts_train, width, label="train")
    ax.bar(x + width / 2, counts_test, width, label="test")
    ax.set_xticks(x)
    ax.set_xlabel("Digit")
    ax.set_ylabel("Count")
    ax.set_title("MNIST — class distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "mnist_distribution.png", dpi=150)
    plt.close(fig)
    print("Saved mnist_distribution.png")


def plot_mean_images(x: np.ndarray, y: np.ndarray) -> None:
    fig, axes = plt.subplots(2, 10, figsize=(14, 3.5))
    for digit in range(10):
        imgs = x[y == digit, :, :, 0]
        mean = imgs.mean(axis=0)
        std = imgs.std(axis=0)
        axes[0, digit].imshow(mean, cmap="gray", vmin=0, vmax=1)
        axes[0, digit].set_title(str(digit))
        axes[0, digit].axis("off")
        axes[1, digit].imshow(std, cmap="hot", vmin=0, vmax=std.max())
        axes[1, digit].axis("off")
    axes[0, 0].set_ylabel("mean", fontsize=9)
    axes[1, 0].set_ylabel("std", fontsize=9)
    fig.suptitle("MNIST — mean and std image per class (train set)")
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "mnist_mean_images.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved mnist_mean_images.png")


if __name__ == "__main__":
    x_train, y_train, x_test, y_test = load_mnist()
    plot_samples(x_train, y_train)
    plot_distribution(y_train, y_test)
    plot_mean_images(x_train, y_train)
