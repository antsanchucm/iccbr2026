"""Embedding space visualizations: PCA, t-SNE, and centroid interpolation."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from iccbr26.config import IMAGES_DIR

# Class pairs to interpolate between: (digit_a, digit_b)
INTERPOLATION_PAIRS = [(1, 7), (3, 8), (4, 9), (5, 6), (0, 1), (2, 5)]

# One color per digit class (0-9)
PALETTE = plt.cm.tab10(np.linspace(0, 1, 10))


def _add_centroids(ax, coords_2d: np.ndarray, labels: np.ndarray) -> None:
    """Overlay class centroids with digit labels on an existing axes."""
    for digit in range(10):
        mask = labels == digit
        cx, cy = coords_2d[mask].mean(axis=0)
        ax.scatter(cx, cy, s=200, color=PALETTE[digit], edgecolors="white",
                   linewidths=1.5, zorder=5)
        text = ax.text(cx, cy, str(digit), fontsize=7, fontweight="bold",
                       ha="center", va="center", color="white", zorder=6)
        text.set_path_effects([pe.withStroke(linewidth=1.5, foreground="black")])


def plot_pca(
    embeddings: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    alpha: float = 0.3,
    point_size: float = 4,
) -> None:
    """Project embeddings to 2D with PCA and plot with class centroids.

    Centroids are computed in the original embedding space and projected
    through the same PCA fit.

    Args:
        embeddings: (N, D) embedding matrix.
        labels: (N,) integer class labels.
        model_name: Used for the plot title and output filename.
        alpha: Transparency of individual points.
        point_size: Size of individual points.
    """
    pca = PCA(n_components=2)
    coords = pca.fit_transform(embeddings)
    var = pca.explained_variance_ratio_

    # Project true centroids through the fitted PCA
    centroids = np.array([embeddings[labels == d].mean(axis=0) for d in range(10)])
    centroid_coords = pca.transform(centroids)

    fig, ax = plt.subplots(figsize=(6, 5))
    for digit in range(10):
        mask = labels == digit
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   s=point_size, alpha=alpha, color=PALETTE[digit], label=str(digit))

    # Plot projected centroids
    for digit in range(10):
        cx, cy = centroid_coords[digit]
        ax.scatter(cx, cy, s=200, color=PALETTE[digit], edgecolors="white",
                   linewidths=1.5, zorder=5)
        text = ax.text(cx, cy, str(digit), fontsize=7, fontweight="bold",
                       ha="center", va="center", color="white", zorder=6)
        text.set_path_effects([pe.withStroke(linewidth=1.5, foreground="black")])

    ax.set_title(f"{model_name} — PCA  (var: {var[0]:.1%} + {var[1]:.1%})")
    ax.set_xlabel(f"PC1 ({var[0]:.1%})")
    ax.set_ylabel(f"PC2 ({var[1]:.1%})")
    ax.legend(title="digit", markerscale=2, fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / f"{model_name}_pca.png", dpi=150)
    plt.close(fig)
    print(f"  Saved {model_name}_pca.png")


def plot_tsne(
    embeddings: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    perplexity: float = 30,
    seed: int = 42,
    alpha: float = 0.3,
    point_size: float = 4,
) -> None:
    """Project embeddings to 2D with t-SNE and plot with class centroids.

    Centroids are the mean of the already-projected 2D points per class,
    since t-SNE does not support projecting new points.

    Args:
        embeddings: (N, D) embedding matrix.
        labels: (N,) integer class labels.
        model_name: Used for the plot title and output filename.
        perplexity: t-SNE perplexity parameter.
        seed: Random seed for reproducibility.
        alpha: Transparency of individual points.
        point_size: Size of individual points.
    """
    coords = TSNE(n_components=2, perplexity=perplexity,
                  random_state=seed, n_jobs=-1).fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(6, 5))
    for digit in range(10):
        mask = labels == digit
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   s=point_size, alpha=alpha, color=PALETTE[digit], label=str(digit))

    _add_centroids(ax, coords, labels)

    ax.set_title(f"{model_name} — t-SNE  (perplexity={perplexity})")
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    ax.legend(title="digit", markerscale=2, fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / f"{model_name}_tsne.png", dpi=150)
    plt.close(fig)
    print(f"  Saved {model_name}_tsne.png")


def plot_interpolation(
    model,
    embeddings: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    n_steps: int = 9,
) -> None:
    """Decode linear interpolations between class centroids in embedding space.

    For each pair in INTERPOLATION_PAIRS, interpolates linearly between the
    two class centroids and decodes each step to a 28x28 image.

    Args:
        model: Trained model with get_decoder() method.
        embeddings: (N, D) embedding matrix.
        labels: (N,) integer class labels.
        model_name: Used for the plot title and output filename.
        n_steps: Number of interpolation steps (including both endpoints).
    """
    decoder = model.get_decoder()
    centroids = np.array([embeddings[labels == d].mean(axis=0) for d in range(10)])

    n_pairs = len(INTERPOLATION_PAIRS)
    fig, axes = plt.subplots(n_pairs, n_steps, figsize=(n_steps * 1.1, n_pairs * 1.3))
    fig.suptitle(f"{model_name} — centroid interpolation", fontsize=11)

    ts = np.linspace(0, 1, n_steps)
    for row, (d_a, d_b) in enumerate(INTERPOLATION_PAIRS):
        z_a, z_b = centroids[d_a], centroids[d_b]
        for col, t in enumerate(ts):
            z = (1 - t) * z_a + t * z_b
            img = decoder.predict(z[np.newaxis], verbose=0)[0, :, :, 0]
            ax = axes[row, col]
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            if col == 0:
                ax.set_title(str(d_a), fontsize=9, pad=2)
            elif col == n_steps - 1:
                ax.set_title(str(d_b), fontsize=9, pad=2)

    fig.tight_layout()
    out = IMAGES_DIR / f"{model_name}_interpolation.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved {model_name}_interpolation.png")
