"""Expert alignment evaluation.

Measures how well a model's embedding distances agree with expert triplet
similarity judgments collected via the Streamlit app.

For each annotated triplet (anchor, closer, farther), the model "agrees" if:
    d(anchor, closer) < d(anchor, farther)

Triplet accuracy = fraction of triplets where the model agrees.
Results are broken down by triplet type (intra-class vs inter-class).
"""

import csv

import numpy as np

from iccbr26.config import RESULTS_DIR
from iccbr26.expert.triplets import TRIPLETS_PATH, load_triplets

ANNOTATIONS_PATH = RESULTS_DIR / "expert_similarity.csv"


def _load_annotations() -> list[dict]:
    """Load expert annotations, converting all fields to int."""
    if not ANNOTATIONS_PATH.exists():
        return []
    with open(ANNOTATIONS_PATH, newline="") as f:
        reader = csv.DictReader(f)
        return [{k: int(v) for k, v in row.items()} for row in reader]


def _is_intra(triplet: dict) -> bool:
    """Return True if all three images belong to the same class."""
    return (
        triplet["anchor_class"]
        == triplet["option_a_class"]
        == triplet["option_b_class"]
    )


def compute(embeddings: np.ndarray) -> dict:
    """Compute expert triplet accuracy for a given embedding matrix.

    Args:
        embeddings: (N, D) array of test-set embeddings, indexed by MNIST
                    test-set position.

    Returns:
        Dict with overall and per-type triplet accuracy and counts.
        Returns an empty dict if no annotations are found.
    """
    annotations = _load_annotations()
    if not annotations:
        return {}

    # Build a lookup from triplet_id → triplet metadata (for intra/inter type)
    triplets_by_id = {t["triplet_id"]: t for t in load_triplets()}

    total = intra_correct = intra_total = inter_correct = inter_total = 0

    for ann in annotations:
        e_anchor = embeddings[ann["anchor_idx"]]
        e_closer = embeddings[ann["closer_idx"]]
        e_farther = embeddings[ann["farther_idx"]]

        d_closer = np.linalg.norm(e_anchor - e_closer)
        d_farther = np.linalg.norm(e_anchor - e_farther)
        agrees = d_closer < d_farther

        total += 1
        triplet = triplets_by_id.get(ann["triplet_id"])
        if triplet and _is_intra(triplet):
            intra_total += 1
            intra_correct += int(agrees)
        else:
            inter_total += 1
            inter_correct += int(agrees)

    correct = intra_correct + inter_correct

    return {
        "triplet_accuracy":       correct / total,
        "triplet_accuracy_intra": intra_correct / intra_total if intra_total else None,
        "triplet_accuracy_inter": inter_correct / inter_total if inter_total else None,
        "n_triplets":             total,
        "n_triplets_intra":       intra_total,
        "n_triplets_inter":       inter_total,
    }


def compute_confidence_accuracy(
    embeddings: np.ndarray,
    coverages: list[float] | None = None,
) -> dict:
    """Compute intra-class accuracy at decreasing coverage levels.

    For each coverage level c, keeps the c-fraction of intra-class triplets
    with the largest relative margin:

        margin = |d_farther - d_closer| / (d_farther + d_closer)  ∈ [0, 1]

    and computes the model's accuracy on that subset.

    Args:
        embeddings: (N, D) array of test-set embeddings.
        coverages: Fractions to evaluate (default: 1.0 down to 0.1 in steps of 0.1).

    Returns:
        Dict with 'coverages', 'accuracies', and 'margins' (threshold at each level).
    """
    if coverages is None:
        coverages = [round(1.0 - i * 0.1, 1) for i in range(10)]  # 1.0 → 0.1

    annotations = _load_annotations()
    if not annotations:
        return {}

    triplets_by_id = {t["triplet_id"]: t for t in load_triplets()}

    # Collect intra-class triplet data
    margins, corrects = [], []
    for ann in annotations:
        triplet = triplets_by_id.get(ann["triplet_id"])
        if not (triplet and _is_intra(triplet)):
            continue

        e_anchor  = embeddings[ann["anchor_idx"]]
        e_closer  = embeddings[ann["closer_idx"]]
        e_farther = embeddings[ann["farther_idx"]]

        d_closer  = float(np.linalg.norm(e_anchor - e_closer))
        d_farther = float(np.linalg.norm(e_anchor - e_farther))
        denom = d_closer + d_farther
        margin = abs(d_farther - d_closer) / denom if denom > 0 else 0.0

        margins.append(margin)
        corrects.append(int(d_closer < d_farther))

    if not margins:
        return {}

    margins  = np.array(margins)
    corrects = np.array(corrects)
    n_total  = len(margins)

    result_coverages, result_accuracies, result_margins = [], [], []
    for cov in coverages:
        k = max(1, int(round(cov * n_total)))
        # Keep the k triplets with the largest margin
        top_k = np.argsort(margins)[-k:]
        acc = corrects[top_k].mean()
        result_coverages.append(cov)
        result_accuracies.append(float(acc))
        result_margins.append(float(margins[top_k].min()))

    return {
        "coverages":  result_coverages,
        "accuracies": result_accuracies,
        "margins":    result_margins,
    }
