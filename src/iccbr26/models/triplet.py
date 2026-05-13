"""Triplet network: shared encoder trained with triplet loss.

Each training sample is a trio (anchor, positive, negative) where:
  - positive: different image, same class as anchor
  - negative: image from a different class

The triplet loss encourages d(a,p) + margin < d(a,n).
At inference, the encoder is used directly to extract embeddings.
"""

from pathlib import Path

import numpy as np
import keras
from keras import ops

from iccbr26.config import MODELS_DIR
from iccbr26.data import load_mnist
from iccbr26.evaluation.evaluate import evaluate_model
from iccbr26.models.base import build_encoder


def make_triplets(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate one triplet per sample in the dataset.

    Args:
        x: Images (N, 28, 28, 1).
        y: Labels (N,).

    Returns:
        (anchors, positives, negatives), each (N, 28, 28, 1).
    """
    class_indices = {d: np.where(y == d)[0] for d in range(10)}
    all_classes = list(range(10))

    anchors   = np.empty_like(x)
    positives = np.empty_like(x)
    negatives = np.empty_like(x)

    for i in range(len(x)):
        label = int(y[i])
        anchors[i] = x[i]
        positives[i] = x[np.random.choice(class_indices[label])]
        neg_label = np.random.choice([d for d in all_classes if d != label])
        negatives[i] = x[np.random.choice(class_indices[neg_label])]

    return anchors, positives, negatives


@keras.saving.register_keras_serializable(package="iccbr26")
class TripletNet(keras.Model):
    """Triplet network with triplet loss added via add_loss."""

    MODEL_NAME = "tripletnet"

    def __init__(self, embedding_dim: int, margin: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        self.embedding_dim = embedding_dim
        self.margin = margin
        self.encoder = build_encoder(embedding_dim)

    def get_config(self):
        return {"embedding_dim": self.embedding_dim, "margin": self.margin}

    def call(self, inputs, training=False):
        anchor, positive, negative = inputs
        z_a = self.encoder(anchor,   training=training)
        z_p = self.encoder(positive, training=training)
        z_n = self.encoder(negative, training=training)

        d_pos = ops.sum(ops.square(z_a - z_p), axis=-1)
        d_neg = ops.sum(ops.square(z_a - z_n), axis=-1)
        loss = ops.mean(ops.maximum(0.0, d_pos - d_neg + self.margin))
        self.add_loss(loss)

        return z_a  # anchor embedding — used at inference

    def get_encoder(self) -> keras.Model:
        return self.encoder

    def save(self, filepath: Path | None = None, **kwargs):
        if filepath is None:
            filepath = MODELS_DIR / f"{self.MODEL_NAME}_dim{self.embedding_dim}.keras"
        super().save(filepath, **kwargs)

    @classmethod
    def load(cls, embedding_dim: int, filepath: Path | None = None) -> "TripletNet":
        if filepath is None:
            filepath = MODELS_DIR / f"{cls.MODEL_NAME}_dim{embedding_dim}.keras"
        return keras.models.load_model(filepath)


def run(embedding_dim: int = 32, margin: float = 0.5, epochs: int = 10, batch_size: int = 128):
    x_train, y_train, x_test, y_test = load_mnist()

    print("Generating triplets...")
    anchors, positives, negatives = make_triplets(x_train, y_train)
    anchors_val, positives_val, negatives_val = make_triplets(x_test, y_test)

    model = TripletNet(embedding_dim, margin)
    model.compile(optimizer="adam")
    model.summary()

    dummy     = np.zeros(len(anchors))
    dummy_val = np.zeros(len(anchors_val))

    model.fit(
        (anchors, positives, negatives), dummy,
        validation_data=((anchors_val, positives_val, negatives_val), dummy_val),
        epochs=epochs,
        batch_size=batch_size,
    )
    model.save()
    evaluate_model(model, x_test, y_test)


if __name__ == "__main__":
    run()
