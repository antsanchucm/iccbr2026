"""Streamlit app for collecting expert triplet similarity judgments.

For each triplet, the user sees an anchor image and two options (A and B),
and clicks the one that looks more similar to the anchor.

Results are appended to results/expert_similarity.csv so the session can be
resumed at any time.

Usage:
    uv run streamlit run src/iccbr26/expert/app.py
"""

import csv
from pathlib import Path

import numpy as np
import streamlit as st

from iccbr26.config import RESULTS_DIR
from iccbr26.data.mnist import load_mnist
from iccbr26.expert.triplets import TRIPLETS_PATH, load_triplets

ANNOTATIONS_PATH = RESULTS_DIR / "expert_similarity.csv"

ANNOTATION_FIELDNAMES = [
    "triplet_id",
    "anchor_idx", "anchor_class",
    "closer_idx", "closer_class",
    "farther_idx", "farther_class",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_annotations() -> set[int]:
    """Return the set of already-annotated triplet IDs."""
    if not ANNOTATIONS_PATH.exists():
        return set()
    with open(ANNOTATIONS_PATH, newline="") as f:
        reader = csv.DictReader(f)
        return {int(row["triplet_id"]) for row in reader}


def _append_annotation(row: dict) -> None:
    """Append one annotation row to the CSV (creates header if needed)."""
    write_header = not ANNOTATIONS_PATH.exists()
    with open(ANNOTATIONS_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ANNOTATION_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _image_array(x_test: np.ndarray, idx: int) -> np.ndarray:
    """Return a (28, 28) uint8 array for display."""
    img = x_test[idx, :, :, 0]          # (28, 28), float32 [0,1]
    return (img * 255).astype(np.uint8)


def _swap_options(triplet: dict, seed: int) -> tuple[dict, dict]:
    """Return (left_option, right_option), order determined by triplet_id seed."""
    rng = np.random.default_rng(seed)
    if rng.integers(2) == 0:
        return (
            {"idx": triplet["option_a_idx"], "cls": triplet["option_a_class"]},
            {"idx": triplet["option_b_idx"], "cls": triplet["option_b_class"]},
        )
    return (
        {"idx": triplet["option_b_idx"], "cls": triplet["option_b_class"]},
        {"idx": triplet["option_a_idx"], "cls": triplet["option_a_class"]},
    )


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Expert Similarity", layout="centered")
st.title("Which image is more similar to the anchor?")

# Load data once per session
@st.cache_data
def get_data():
    _, _, x_test, y_test = load_mnist()
    return x_test, y_test

@st.cache_data
def get_triplets():
    if not TRIPLETS_PATH.exists():
        st.error(
            f"Triplets file not found: {TRIPLETS_PATH}\n\n"
            "Run `uv run python -m iccbr26.expert.triplets` first."
        )
        st.stop()
    return load_triplets()

x_test, y_test = get_data()
triplets = get_triplets()

annotated_ids = _load_annotations()
remaining = [t for t in triplets if t["triplet_id"] not in annotated_ids]

# Progress
total = len(triplets)
done = len(annotated_ids)
st.progress(done / total, text=f"{done} / {total} triplets annotated")

if not remaining:
    st.success("All triplets have been annotated!")
    st.stop()

triplet = remaining[0]
tid = triplet["triplet_id"]

# Determine display order (stable across page refreshes via seed = triplet_id)
left, right = _swap_options(triplet, seed=tid)

# Layout: anchor centered, then two columns for options
st.markdown("---")
_, col_anchor, _ = st.columns([2, 1, 2])
with col_anchor:
    st.markdown("**Anchor**")
    st.image(
        _image_array(x_test, triplet["anchor_idx"]),
        width=140,
        caption="",
    )

st.markdown("---")
st.markdown("**Which option looks more like the anchor?**")

col_left, col_right = st.columns(2)

with col_left:
    _, img_col_l, _ = st.columns([1, 2, 1])
    with img_col_l:
        st.image(_image_array(x_test, left["idx"]), width=140)
    if st.button("← Option A", use_container_width=True, key="btn_left"):
        _append_annotation({
            "triplet_id":   tid,
            "anchor_idx":   triplet["anchor_idx"],
            "anchor_class": triplet["anchor_class"],
            "closer_idx":   left["idx"],
            "closer_class": left["cls"],
            "farther_idx":  right["idx"],
            "farther_class": right["cls"],
        })
        st.rerun()

with col_right:
    _, img_col_r, _ = st.columns([1, 2, 1])
    with img_col_r:
        st.image(_image_array(x_test, right["idx"]), width=140)
    if st.button("Option B →", use_container_width=True, key="btn_right"):
        _append_annotation({
            "triplet_id":   tid,
            "anchor_idx":   triplet["anchor_idx"],
            "anchor_class": triplet["anchor_class"],
            "closer_idx":   right["idx"],
            "closer_class": right["cls"],
            "farther_idx":  left["idx"],
            "farther_class": left["cls"],
        })
        st.rerun()

