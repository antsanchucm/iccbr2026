"""Round-trip error (RTE) for encoder-decoder models.

Measures latent space coherence: given a point z, decode it to an image,
re-encode the image, and measure how far we moved:

    RTE(z) = ||z - encoder(decoder(z))||₂

Three conditions test different regions of the latent space:
  - real         : z = encoder(x) — on-manifold points
  - interpolated : z = α·zᵢ + (1-α)·zⱼ, α ∈ {0.25, 0.5, 0.75}
  - sampled      : z ~ N(μ̂, Σ̂) fitted to the real embeddings
"""

import numpy as np
import keras


def _rte(z: np.ndarray, encoder: keras.Model, decoder: keras.Model) -> np.ndarray:
    """Compute per-sample round-trip error."""
    images = decoder.predict(z, verbose=0)
    z_prime = encoder.predict(images, verbose=0)
    return np.linalg.norm(z - z_prime, axis=-1)


def _mean_pairwise_distance(embeddings: np.ndarray, n_samples: int = 2000, seed: int = 42) -> float:
    """Estimate mean pairwise L2 distance via random subsampling."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(embeddings), size=min(n_samples, len(embeddings)), replace=False)
    subset = embeddings[idx]
    diff = subset[:, np.newaxis, :] - subset[np.newaxis, :, :]
    dists = np.sqrt((diff ** 2).sum(axis=-1))
    return float(dists[np.triu_indices(len(subset), k=1)].mean())


def rte_real(
    encoder: keras.Model,
    decoder: keras.Model,
    embeddings: np.ndarray,
) -> float:
    """RTE on real embeddings (on-manifold condition).

    Args:
        encoder: Encoder model.
        decoder: Decoder model.
        embeddings: (N, D) embeddings from encoder(x_test).

    Returns:
        Mean RTE over all samples.
    """
    errors = _rte(embeddings, encoder, decoder)
    return float(errors.mean())


def rte_interpolated(
    encoder: keras.Model,
    decoder: keras.Model,
    embeddings: np.ndarray,
    alphas: list[float] = (0.25, 0.5, 0.75),
    n_pairs: int = 2000,
    seed: int = 42,
) -> float:
    """RTE on linear interpolations between pairs of real embeddings.

    Args:
        encoder: Encoder model.
        decoder: Decoder model.
        embeddings: (N, D) embeddings from encoder(x_test).
        alphas: Interpolation weights to evaluate.
        n_pairs: Number of random pairs to sample.
        seed: Random seed.

    Returns:
        Mean RTE over all interpolated points.
    """
    rng = np.random.default_rng(seed)
    N = len(embeddings)
    idx_a = rng.integers(0, N, size=n_pairs)
    idx_b = rng.integers(0, N, size=n_pairs)

    all_errors = []
    for alpha in alphas:
        z_interp = (1 - alpha) * embeddings[idx_a] + alpha * embeddings[idx_b]
        all_errors.append(_rte(z_interp, encoder, decoder))

    return float(np.concatenate(all_errors).mean())


def rte_sampled(
    encoder: keras.Model,
    decoder: keras.Model,
    embeddings: np.ndarray,
    n_samples: int = 2000,
    seed: int = 42,
) -> float:
    """RTE on random samples from the empirical Gaussian of the embeddings.

    Args:
        encoder: Encoder model.
        decoder: Decoder model.
        embeddings: (N, D) embeddings used to fit the Gaussian.
        n_samples: Number of random points to draw.
        seed: Random seed.

    Returns:
        Mean RTE over all sampled points.
    """
    rng = np.random.default_rng(seed)
    mu = embeddings.mean(axis=0)
    cov = np.cov(embeddings, rowvar=False)
    z_random = rng.multivariate_normal(mu, cov, size=n_samples).astype("float32")
    errors = _rte(z_random, encoder, decoder)
    return float(errors.mean())


def compute(
    encoder: keras.Model,
    decoder: keras.Model,
    embeddings: np.ndarray,
) -> dict:
    """Compute all three RTE conditions for an encoder-decoder model.

    Args:
        encoder: The encoder model.
        decoder: The decoder model.
        embeddings: (N, D) embeddings from encoder(x_test).

    Returns:
        Dict with absolute and relative RTE for each condition.
    """
    mpd = _mean_pairwise_distance(embeddings)

    abs_real    = rte_real(encoder, decoder, embeddings)
    abs_interp  = rte_interpolated(encoder, decoder, embeddings)
    abs_sampled = rte_sampled(encoder, decoder, embeddings)

    return {
        "mean_pairwise_distance": mpd,
        "rte_real":               abs_real,
        "rte_interpolated":       abs_interp,
        "rte_sampled":            abs_sampled,
        "rte_real_rel":           abs_real    / mpd,
        "rte_interpolated_rel":   abs_interp  / mpd,
        "rte_sampled_rel":        abs_sampled / mpd,
    }
