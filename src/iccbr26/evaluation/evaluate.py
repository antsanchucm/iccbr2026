"""Evaluation orchestrator.

Runs all metric blocks for every trained model and saves results to
results/<model_name>_metrics.json.

Usage:
    uv run python -m iccbr26.evaluation.evaluate
"""

import json

from iccbr26.config import PROJECT_ROOT, RESULTS_DIR
from iccbr26.data import load_mnist
from iccbr26.evaluation import class_structure, expert, geometry, roundtrip, visualize

def evaluate_model(model, x_test, y_test, save: bool = True) -> dict:
    """Run all metrics for a single model.

    Args:
        model: A trained model instance from iccbr26.models.
        x_test: Test images (N, 28, 28, 1).
        y_test: Test labels (N,).
        save: If True, write metrics to results/<model_name>_metrics.json.

    Returns:
        Metrics dict ready to be serialised as JSON.
    """
    model_name = model.MODEL_NAME
    print(f"\n{'='*50}")
    print(f"  {model_name}  (dim={model.embedding_dim})")
    print(f"{'='*50}")

    encoder = model.get_encoder()
    embeddings = encoder.predict(x_test, batch_size=256, verbose=0)

    print("  class structure...", end=" ", flush=True)
    cs = class_structure.compute(embeddings, y_test)
    print("done")

    print("  geometry...", end=" ", flush=True)
    geo = geometry.compute(embeddings)
    print("done")

    print("  round-trip...", end=" ", flush=True)
    rt = (roundtrip.compute(encoder, model.get_decoder(), embeddings)
          if hasattr(model, "get_decoder") else {})
    print("done")

    print("  expert alignment...", end=" ", flush=True)
    exp = expert.compute(embeddings)
    exp_conf = expert.compute_confidence_accuracy(embeddings)
    print("done")

    print("  visualizations...", end=" ", flush=True)
    visualize.plot_pca(embeddings, y_test, model_name)
    visualize.plot_tsne(embeddings, y_test, model_name)
    if hasattr(model, "get_decoder"):
        visualize.plot_interpolation(model, embeddings, y_test, model_name)
    print("done")

    metrics = {
        "model":               model_name,
        "embedding_dim":       model.embedding_dim,
        "class_structure":     cs,
        "geometry":            geo,
        "roundtrip":           rt,
        "expert":              exp,
        "expert_confidence":   exp_conf,
    }

    if save:
        out_path = RESULTS_DIR / f"{model_name}_metrics.json"
        with open(out_path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"  Saved → {out_path.relative_to(PROJECT_ROOT)}")

    return metrics


def run(embedding_dim: int = 32) -> dict[str, dict]:
    """Evaluate all models and save results.

    Args:
        embedding_dim: Embedding size used during training.

    Returns:
        Dict mapping model name → metrics dict.
    """
    from iccbr26.models.autoencoder import Autoencoder
    from iccbr26.models.classifier import Classifier
    from iccbr26.models.classifier_ae import ClassifierAE
    from iccbr26.models.prototype_vae import PrototypeVAE
    from iccbr26.models.triplet import TripletNet
    from iccbr26.models.vae import VAE

    _, _, x_test, y_test = load_mnist()
    models = [Autoencoder.load(embedding_dim),
              Classifier.load(embedding_dim),
              ClassifierAE.load(embedding_dim),
              PrototypeVAE.load(embedding_dim),
              VAE.load(embedding_dim),
              TripletNet.load(embedding_dim)]

    all_results = {}
    for model in models:
        metrics = evaluate_model(model, x_test, y_test)
        all_results[model.MODEL_NAME] = metrics

    return all_results


if __name__ == "__main__":
    run()
