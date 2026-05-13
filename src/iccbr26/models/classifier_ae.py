"""ClassifierAE: dual-head model combining reconstruction and classification.

The encoder is shared between two heads:
  - Decoder head: reconstructs the input image (MSE loss)
  - Classifier head: predicts the digit class (CrossEntropy loss)

total_loss = alpha * mse + beta * crossentropy

At inference, the encoder is used directly to extract embeddings.
"""

from pathlib import Path

import keras

from iccbr26.config import MODELS_DIR
from iccbr26.data.mnist import load_mnist
from iccbr26.evaluation.evaluate import evaluate_model
from iccbr26.models.base import build_decoder, build_encoder


@keras.saving.register_keras_serializable(package="iccbr26")
class ClassifierAE(keras.Model):
    """Dual-head model: shared encoder + decoder + softmax classifier."""

    MODEL_NAME = "classifier_ae"

    def __init__(self, embedding_dim: int, alpha: float = 1.0, beta: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.embedding_dim = embedding_dim
        self.alpha = alpha
        self.beta = beta
        self.encoder = build_encoder(embedding_dim)
        self.decoder = build_decoder(embedding_dim)
        self.classifier_head = keras.layers.Dense(10, activation="softmax", name="classifier_head")

    def get_config(self):
        return {"embedding_dim": self.embedding_dim, "alpha": self.alpha, "beta": self.beta}

    def call(self, x, training=False):
        z = self.encoder(x, training=training)
        reconstruction = self.decoder(z, training=training)
        logits = self.classifier_head(z, training=training)
        return reconstruction, logits

    def get_encoder(self) -> keras.Model:
        return self.encoder

    def get_decoder(self) -> keras.Model:
        return self.decoder

    def save(self, filepath: Path | None = None, **kwargs):
        if filepath is None:
            filepath = MODELS_DIR / f"{self.MODEL_NAME}_dim{self.embedding_dim}.keras"
        super().save(filepath, **kwargs)

    @classmethod
    def load(cls, embedding_dim: int, filepath: Path | None = None) -> "ClassifierAE":
        if filepath is None:
            filepath = MODELS_DIR / f"{cls.MODEL_NAME}_dim{embedding_dim}.keras"
        return keras.models.load_model(filepath)


def run(
    embedding_dim: int = 32,
    alpha: float = 1.0,
    beta: float = 1.0,
    epochs: int = 10,
    batch_size: int = 128,
):
    x_train, y_train, x_test, y_test = load_mnist()

    model = ClassifierAE(embedding_dim, alpha=alpha, beta=beta)

    # Compile with one loss per output head, weighted by alpha and beta
    model.compile(
        optimizer="adam",
        loss=["mse", "sparse_categorical_crossentropy"],
        loss_weights=[alpha, beta],
    )
    model.summary()
    model.fit(
        x_train, [x_train, y_train],
        validation_data=(x_test, [x_test, y_test]),
        epochs=epochs,
        batch_size=batch_size,
    )
    model.save()
    evaluate_model(model, x_test, y_test)


if __name__ == "__main__":
    run()
