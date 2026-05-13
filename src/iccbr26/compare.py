"""Comparative visualisation of embedding space metrics across models.

Generates four figures saved to images/:
  - compare_class_structure.png  : bar charts for class structure metrics
  - compare_geometry.png         : bar charts for geometry metrics
  - compare_roundtrip.png        : bar charts for round-trip error (AE + VAE)
  - compare_radar.png            : radar chart with all normalised metrics

Usage:
    uv run python -m iccbr26.compare
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from iccbr26.config import IMAGES_DIR, RESULTS_DIR
from iccbr26.data import load_mnist
from iccbr26.models import Autoencoder, VAE, ClassifierAE, PrototypeVAE   

MODELS = ["autoencoder", "vae", "classifier", "tripletnet", "classifier_ae", "prototype_vae"]
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2", "#64B5CD"]

# Metrics where lower is better (will be inverted for radar normalisation)
LOWER_IS_BETTER = {"intra_inter_ratio", "hubness",
                   "rte_real", "rte_interpolated", "rte_sampled"}


def load_results() -> dict[str, dict]:
    results = {}
    for name in MODELS:
        path = RESULTS_DIR / f"{name}_metrics.json"
        with open(path) as f:
            results[name] = json.load(f)
    return results


def _bar_group(
    ax: plt.Axes,
    results: dict,
    metrics: list[tuple[str, str]],  # (key, label)
    section: str,
) -> None:
    """Draw a grouped bar chart on ax."""
    n_metrics = len(metrics)
    n_models = len(MODELS)
    width = 0.7 / n_models
    x = np.arange(n_metrics)

    for i, (name, color) in enumerate(zip(MODELS, COLORS)):
        values = [results[name][section][key] for key, _ in metrics]
        bars = ax.bar(x + i * width, values, width, label=name, color=color)

    ax.set_xticks(x + width * (n_models - 1) / 2)
    ax.set_xticklabels([label for _, label in metrics])
    ax.legend(fontsize=8)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))


def plot_class_structure(results: dict) -> None:
    metrics = [
        ("knn_accuracy",      "kNN acc (LOO)"),
        ("silhouette",        "Silhouette"),
        ("intra_inter_ratio", "Intra/inter ratio"),
    ]
    fig, ax = plt.subplots(figsize=(8, 4))
    _bar_group(ax, results, metrics, "class_structure")
    ax.set_title("Class structure metrics")
    ax.axhline(0, color="black", linewidth=0.5)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "compare_class_structure.png", dpi=150)
    plt.close(fig)
    print("Saved compare_class_structure.png")


def plot_geometry(results: dict) -> None:
    metrics = [
        ("participation_ratio",    "Part. ratio"),
        ("intrinsic_dim",          "Intrinsic dim"),
        ("distance_concentration", "Dist. conc."),
        ("hubness",                "Hubness"),
    ]
    fig, ax = plt.subplots(figsize=(9, 4))
    _bar_group(ax, results, metrics, "geometry")
    ax.set_title("Geometry metrics")
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "compare_geometry.png", dpi=150)
    plt.close(fig)
    print("Saved compare_geometry.png")


def plot_roundtrip(results: dict) -> None:
    rt_models = [m for m in MODELS if results[m]["roundtrip"]]
    rt_colors = [COLORS[MODELS.index(m)] for m in rt_models]
    metrics = [
        ("rte_real_rel",         "Real"),
        ("rte_interpolated_rel", "Interpolated"),
        ("rte_sampled_rel",      "Sampled"),
    ]

    n_metrics = len(metrics)
    n_models = len(rt_models)
    width = 0.7 / n_models
    x = np.arange(n_metrics)

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (name, color) in enumerate(zip(rt_models, rt_colors)):
        values = [results[name]["roundtrip"][key] for key, _ in metrics]
        ax.bar(x + i * width, values, width, label=name, color=color)

    ax.set_xticks(x + width * (n_models - 1) / 2)
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_title("Round-trip error by condition (relative to mean pairwise distance)")
    ax.set_ylabel("RTE / mean pairwise distance")
    ax.axhline(1, color="black", linewidth=0.8, linestyle="--", label="RTE = MPD")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "compare_roundtrip.png", dpi=150)
    plt.close(fig)
    print("Saved compare_roundtrip.png")


def plot_expert(results: dict) -> None:
    exp_models = [m for m in MODELS if results[m].get("expert")]
    exp_colors = [COLORS[MODELS.index(m)] for m in exp_models]

    metrics = [
        ("triplet_accuracy_intra", "Intra-class"),
        ("triplet_accuracy_inter", "Inter-class"),
    ]

    n_metrics = len(metrics)
    n_models = len(exp_models)
    width = 0.7 / n_models
    x = np.arange(n_metrics)

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (name, color) in enumerate(zip(exp_models, exp_colors)):
        values = [results[name]["expert"][key] for key, _ in metrics]
        ax.bar(x + i * width, values, width, label=name, color=color)

    ax.axhline(0.5, color="black", linewidth=0.8, linestyle="--", label="random baseline")
    ax.set_xticks(x + width * (n_models - 1) / 2)
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Triplet accuracy")
    ax.set_title("Expert alignment: triplet accuracy")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "compare_expert.png", dpi=150)
    plt.close(fig)
    print("Saved compare_expert.png")


def plot_radar(results: dict) -> None:
    # Collect all scalar metrics (exclude roundtrip — only 2 models)
    metric_keys = [
        ("class_structure", "knn_accuracy",          "kNN acc"),
        ("class_structure", "silhouette",             "Silhouette"),
        ("class_structure", "intra_inter_ratio",      "Intra/inter"),
        ("geometry",        "participation_ratio",    "Part. ratio"),
        ("geometry",        "intrinsic_dim",          "Intrinsic dim"),
        ("geometry",        "distance_concentration", "Dist. conc."),
        ("geometry",        "hubness",                "Hubness"),
        ("expert",          "triplet_accuracy",       "Expert align."),
    ]

    # Only include models that have expert metrics
    radar_models = [m for m in MODELS if results[m].get("expert")]
    radar_colors = [COLORS[MODELS.index(m)] for m in radar_models]

    # Build raw values matrix (models × metrics)
    raw = np.array([
        [results[m][section][key] for section, key, _ in metric_keys]
        for m in radar_models
    ], dtype=float)

    # Normalise each metric to [0, 1]; invert lower-is-better metrics
    labels = [label for _, _, label in metric_keys]
    keys   = [key   for _, key, _   in metric_keys]
    norm = raw.copy()
    for j, key in enumerate(keys):
        col = norm[:, j]
        mn, mx = col.min(), col.max()
        if mx > mn:
            norm[:, j] = (col - mn) / (mx - mn)
        else:
            norm[:, j] = 0.5
        if key in LOWER_IS_BETTER:
            norm[:, j] = 1 - norm[:, j]

    # Radar setup
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={"polar": True})
    for i, (name, color) in enumerate(zip(radar_models, radar_colors)):
        values = norm[i].tolist() + norm[i][:1].tolist()
        ax.plot(angles, values, color=color, linewidth=1.5, label=name)
        ax.fill(angles, values, color=color, alpha=0.1)

    ax.set_thetagrids(np.degrees(angles[:-1]), labels, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_yticklabels([])
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=8)
    ax.set_title("Embedding space metrics (normalised, higher = better)",
                 pad=20, fontsize=10)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "compare_radar.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved compare_radar.png")


def save_table(results: dict) -> None:
    columns = [
        # (section, key, label, format)
        ("class_structure", "knn_accuracy",          "kNN acc",        ".3f"),
        ("class_structure", "silhouette",             "Silhouette",     ".3f"),
        ("class_structure", "intra_inter_ratio",      "Intra/inter",    ".3f"),
        ("geometry",        "participation_ratio",    "Part. ratio",    ".3f"),
        ("geometry",        "intrinsic_dim",          "Intrinsic dim",  ".0f"),
        ("geometry",        "distance_concentration", "Dist. conc.",    ".3f"),
        ("geometry",        "hubness",                "Hubness",        ".3f"),
        ("roundtrip",       "rte_real_rel",           "RTE real",       ".3f"),
        ("roundtrip",       "rte_interpolated_rel",   "RTE interp.",    ".3f"),
        ("roundtrip",       "rte_sampled_rel",        "RTE sampled",    ".3f"),
        ("expert",          "triplet_accuracy",       "Expert (global)",".3f"),
        ("expert",          "triplet_accuracy_intra", "Expert (intra)", ".3f"),
        ("expert",          "triplet_accuracy_inter", "Expert (inter)", ".3f"),
    ]

    def fmt(m, section, key, fstr):
        val = results[m].get(section, {}).get(key)
        return f"{val:{fstr}}" if val is not None else "—"

    headers = ["Model"] + [label for _, _, label, _ in columns]
    col_widths = [max(len(h), max(len(fmt(m, s, k, f)) for m in MODELS))
                  for h, (s, k, _, f) in zip(headers[1:], columns)]
    col_widths = [max(len(headers[0]), max(len(m) for m in MODELS))] + col_widths

    def row_str(cells):
        return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, col_widths)) + " |"

    sep = "| " + " | ".join("-" * w for w in col_widths) + " |"

    lines = [row_str(headers), sep]
    for m in MODELS:
        cells = [m] + [fmt(m, s, k, f) for s, k, _, f in columns]
        lines.append(row_str(cells))

    table = "\n".join(lines)
    print("\n" + table)

    out_path = RESULTS_DIR / "comparison_table.md"
    out_path.write_text(table + "\n")
    print(f"\nSaved comparison_table.md")


def plot_confidence_accuracy(results: dict) -> None:
    """Coverage-accuracy curve for intra-class triplets.

    For each model, shows how accuracy on intra-class triplets improves
    as we restrict to the subset with the largest relative distance margin.
    """
    fig, ax = plt.subplots(figsize=(7, 4))

    for name, color in zip(MODELS, COLORS):
        conf = results[name].get("expert_confidence")
        if not conf:
            continue
        coverages  = [c * 100 for c in conf["coverages"]]
        accuracies = [a * 100 for a in conf["accuracies"]]
        ax.plot(coverages, accuracies, marker="o", markersize=4,
                color=color, label=name, linewidth=1.5)

    ax.axhline(50, color="black", linewidth=0.8, linestyle="--", label="random baseline")
    ax.set_xlabel("Coverage (% of intra-class triplets retained)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Intra-class accuracy vs. coverage (sorted by distance margin)")
    ax.set_xlim(105, -5)   # descending: most confident on the right
    ax.set_ylim(40, 105)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.0f%%"))
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "compare_confidence_accuracy.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved compare_confidence_accuracy.png")


def save_confidence_table(results: dict) -> None:
    """Save intra-class confidence-accuracy data as a markdown table."""
    # Collect coverages from first available model
    coverages = None
    for name in MODELS:
        conf = results[name].get("expert_confidence")
        if conf:
            coverages = conf["coverages"]
            break
    if coverages is None:
        return

    cov_labels = [f"{int(c*100)}%" for c in coverages]
    headers = ["Model"] + cov_labels

    def fmt_row(name):
        conf = results[name].get("expert_confidence", {})
        accs = conf.get("accuracies", [])
        cells = [name] + [f"{a:.1%}" if i < len(accs) else "—" for i, a in enumerate(accs)]
        return cells

    col_widths = [max(len(h), max(len(fmt_row(m)[j]) for m in MODELS))
                  for j, h in enumerate(headers)]

    def row_str(cells):
        return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, col_widths)) + " |"

    sep = "| " + " | ".join("-" * w for w in col_widths) + " |"
    lines = ["## Intra-class accuracy by coverage level\n",
             row_str(headers), sep]
    for name in MODELS:
        lines.append(row_str(fmt_row(name)))

    lines += [
        "",
        "_Coverage = fraction of intra-class triplets retained, sorted descending by_",
        "_relative distance margin |d\\_farther − d\\_closer| / (d\\_farther + d\\_closer)._",
    ]

    out_path = RESULTS_DIR / "confidence_accuracy_table.md"
    out_path.write_text("\n".join(lines) + "\n")
    print(f"Saved confidence_accuracy_table.md")


def plot_sampled_reconstructions(n_samples: int = 8, seed: int = 42) -> None:
    """Decoded images for points sampled from each model's empirical Gaussian."""
    decoder_models = [
        ("Autoencoder", Autoencoder),
        ("VAE",         VAE),
        ("ClassifierAE", ClassifierAE),
        ("ProtoVAE",    PrototypeVAE),
    ]
    embedding_dim = 32
    _, _, x_test, _ = load_mnist()

    fig, axes = plt.subplots(len(decoder_models), n_samples,
                             figsize=(n_samples * 1.1, len(decoder_models) * 1.3))
    fig.suptitle(r"Sampled reconstructions  ($z \sim \mathcal{N}(\hat{\mu}, \hat{\Sigma})$)",
                 fontsize=11)

    for row, (label, ModelClass) in enumerate(decoder_models):
        model    = ModelClass.load(embedding_dim)
        encoder  = model.get_encoder()
        decoder  = model.get_decoder()
        emb      = encoder.predict(x_test, batch_size=256, verbose=0)

        rng = np.random.default_rng(seed)
        mu  = emb.mean(axis=0)
        cov = np.cov(emb, rowvar=False)
        z   = rng.multivariate_normal(mu, cov, size=n_samples).astype("float32")
        imgs = decoder.predict(z, verbose=0)

        for col in range(n_samples):
            ax = axes[row, col]
            ax.imshow(imgs[col, :, :, 0], cmap="gray", vmin=0, vmax=1)
            ax.axis("off")

        axes[row, 0].text(-0.12, 0.5, label, transform=axes[row, 0].transAxes,
                          fontsize=8, va="center", ha="right", rotation=0)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(IMAGES_DIR / f"compare_sampled.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved compare_sampled.pdf / .png")


def plot_combined_interpolation(pair: tuple = (5, 6), n_steps: int = 8) -> None:
    """Linear interpolation between two class centroids for all four decoder models."""
    decoder_models = [
        ("Autoencoder", Autoencoder),
        ("VAE",         VAE),
        ("ClassifierAE", ClassifierAE),
        ("ProtoVAE",    PrototypeVAE),
    ]
    embedding_dim = 32
    _, _, x_test, y_test = load_mnist()

    d_a, d_b = pair
    ts = np.linspace(0, 1, n_steps)

    fig, axes = plt.subplots(len(decoder_models), n_steps,
                             figsize=(n_steps * 1.1, len(decoder_models) * 1.3))

    for row, (label, ModelClass) in enumerate(decoder_models):
        model    = ModelClass.load(embedding_dim)
        encoder  = model.get_encoder()
        decoder  = model.get_decoder()
        emb      = encoder.predict(x_test, batch_size=256, verbose=0)

        centroids = np.array([emb[y_test == d].mean(axis=0) for d in range(10)])
        z_a, z_b  = centroids[d_a], centroids[d_b]

        for col, t in enumerate(ts):
            z   = ((1 - t) * z_a + t * z_b)[np.newaxis].astype("float32")
            img = decoder.predict(z, verbose=0)[0, :, :, 0]
            ax  = axes[row, col]
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            if col == 0:
                ax.set_title(str(d_a), fontsize=9, pad=2)
            elif col == n_steps - 1:
                ax.set_title(str(d_b), fontsize=9, pad=2)

        axes[row, 0].text(-0.12, 0.5, label, transform=axes[row, 0].transAxes,
                          fontsize=8, va="center", ha="right", rotation=0)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(IMAGES_DIR / f"compare_interpolation.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved compare_interpolation.pdf / .png")


if __name__ == "__main__":
    results = load_results()
    plot_class_structure(results)
    plot_geometry(results)
    plot_roundtrip(results)
    plot_expert(results)
    plot_radar(results)
    plot_confidence_accuracy(results)
    save_table(results)
    save_confidence_table(results)
    plot_sampled_reconstructions()
    plot_combined_interpolation()
