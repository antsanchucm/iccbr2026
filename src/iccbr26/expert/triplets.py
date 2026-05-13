"""Generate and persist expert-evaluation triplets.

Each triplet = (anchor, option_a, option_b) where the user will judge which
option is more similar to the anchor.

Distribution (configurable, default 50/50):
  intra-class  — all three images from the same digit class
  inter-class  — anchor and option_a from the same class, option_b from a
                 different randomly chosen class

Output: results/triplets.csv
Columns: triplet_id, anchor_idx, anchor_class, option_a_idx, option_a_class,
         option_b_idx, option_b_class

Usage:
    uv run python -m iccbr26.expert.triplets                       # 1000 triplets, 50% inter
    uv run python -m iccbr26.expert.triplets --n 500 --inter 0.3   # custom count and ratio
"""

import argparse
import csv

import numpy as np

from iccbr26.config import RESULTS_DIR
from iccbr26.data.mnist import load_mnist

TRIPLETS_PATH = RESULTS_DIR / "triplets.csv"

FIELDNAMES = [
    "triplet_id",
    "anchor_idx", "anchor_class",
    "option_a_idx", "option_a_class",
    "option_b_idx", "option_b_class",
]


def _class_indices(y: np.ndarray) -> dict[int, np.ndarray]:
    return {d: np.where(y == d)[0] for d in range(10)}


def generate_triplets(n: int = 1000, inter_ratio: float = 0.5, seed: int = 42) -> list[dict]:
    """Generate n triplets from the MNIST test set.

    Args:
        n: Number of triplets to generate.
        inter_ratio: Fraction of inter-class triplets (default 0.5).
        seed: Random seed.

    Returns:
        List of dicts with keys matching FIELDNAMES.
    """
    rng = np.random.default_rng(seed)
    _, _, x_test, y_test = load_mnist()
    ci = _class_indices(y_test)

    n_inter = round(n * inter_ratio)
    n_intra = n - n_inter

    triplets = []

    # --- intra-class triplets ---
    # Pick a random class, then sample 3 distinct images from it
    classes = rng.integers(0, 10, size=n_intra)
    for t_id, cls in enumerate(classes):
        idxs = rng.choice(ci[int(cls)], size=3, replace=False)
        triplets.append({
            "triplet_id": t_id,
            "anchor_idx": int(idxs[0]), "anchor_class": int(cls),
            "option_a_idx": int(idxs[1]), "option_a_class": int(cls),
            "option_b_idx": int(idxs[2]), "option_b_class": int(cls),
        })

    # --- inter-class triplets ---
    # anchor + option_a from class A; option_b from a randomly chosen different class
    anchor_classes = rng.integers(0, 10, size=n_inter)
    for k, cls_a in enumerate(anchor_classes):
        cls_a = int(cls_a)
        other_classes = [c for c in range(10) if c != cls_a]
        cls_b = int(rng.choice(other_classes))
        anchor_idx = int(rng.choice(ci[cls_a]))
        opt_a_idx  = int(rng.choice(ci[cls_a]))
        opt_b_idx  = int(rng.choice(ci[cls_b]))
        triplets.append({
            "triplet_id": n_intra + k,
            "anchor_idx": anchor_idx, "anchor_class": cls_a,
            "option_a_idx": opt_a_idx,  "option_a_class": cls_a,
            "option_b_idx": opt_b_idx,  "option_b_class": cls_b,
        })

    # Shuffle so intra/inter are interleaved, reassign sequential IDs
    rng.shuffle(triplets)
    for i, t in enumerate(triplets):
        t["triplet_id"] = i

    return triplets


def save_triplets(triplets: list[dict], path=TRIPLETS_PATH) -> None:
    """Append triplets to CSV, creating the file with header if it does not exist."""
    write_header = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerows(triplets)
    print(f"Appended {len(triplets)} triplets → {path}")


def load_triplets(path=TRIPLETS_PATH) -> list[dict]:
    """Load triplets from CSV, converting numeric fields to int."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    int_fields = set(FIELDNAMES)  # all fields are integers here
    return [{k: int(v) for k, v in row.items()} for row in rows]


def run(n: int = 1000, inter_ratio: float = 0.5, seed: int = 42) -> None:
    existing = load_triplets() if TRIPLETS_PATH.exists() else []
    id_offset = max((t["triplet_id"] for t in existing), default=-1) + 1
    triplets = generate_triplets(n=n, inter_ratio=inter_ratio, seed=seed)
    for i, t in enumerate(triplets):
        t["triplet_id"] = id_offset + i
    save_triplets(triplets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--inter", type=float, default=0.5, dest="inter_ratio")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(n=args.n, inter_ratio=args.inter_ratio, seed=args.seed)
