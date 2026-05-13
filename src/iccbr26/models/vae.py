"""Variational Autoencoder (VAE): probabilistic encoder + symmetric decoder.

The encoder outputs (mu, log_var) instead of a single embedding.
At inference time, mu is used as the embedding (no sampling noise).
"""

from pathlib import Path

import keras
from keras import ops

from iccbr26.config import MODELS_DIR
from iccbr26.data import load_mnist
from iccbr26.evaluation.evaluate import evaluate_model
from iccbr26.models.base import build_backbone, build_decoder

def build_vae_encoder(embedding_dim: int) -> keras.Model:
    """Build the VAE encoder: shared backbone + two Dense heads (mu, log_var).

    Returns:
        A Keras Model mapping (28, 28, 1) → (mu, log_var), each (embedding_dim,).
    """
    backbone = build_backbone()
    inputs = backbone.input
    mu      = keras.layers.Dense(embedding_dim, name="mu")(backbone.output)
    log_var = keras.layers.Dense(embedding_dim, name="log_var")(backbone.output)
    return keras.Model(inputs, [mu, log_var], name="vae_encoder")


@keras.saving.register_keras_serializable(package="iccbr26")
class VAE(keras.Model):
    """Full VAE model with KL loss added via add_loss."""

    MODEL_NAME = "vae"

    def __init__(self, embedding_dim: int, beta: float = 1e-3, **kwargs):
        super().__init__(**kwargs)
        self.embedding_dim = embedding_dim
        self.beta = beta
        self.encoder = build_vae_encoder(embedding_dim)
        self.decoder = build_decoder(embedding_dim)

    def get_config(self):
        return {"embedding_dim": self.embedding_dim, "beta": self.beta}

    def call(self, x, training=False):
        mu, log_var = self.encoder(x, training=training)

        if training:
            eps = keras.random.normal(shape=ops.shape(mu))
            z = mu + eps * ops.exp(0.5 * log_var)
        else:
            z = mu  # at inference, use the mean directly

        x_reconstructed = self.decoder(z, training=training)

        # KL divergence loss: -0.5 * sum(1 + log_var - mu^2 - exp(log_var))
        kl_loss = -0.5 * ops.sum(
            1 + log_var - ops.square(mu) - ops.exp(log_var), axis=-1
        )
        self.add_loss(self.beta * ops.mean(kl_loss))

        return x_reconstructed

    def get_encoder(self) -> keras.Model:
        """Return a Model mapping images → mu (no log_var)."""
        return keras.Model(self.encoder.input, self.encoder.output[0], name="encoder")

    def get_decoder(self) -> keras.Model:
        return self.decoder

    def save(self, filepath: Path | None = None, **kwargs):
        if filepath is None:
            filepath = MODELS_DIR / f"{self.MODEL_NAME}_dim{self.embedding_dim}.keras"
        super().save(filepath, **kwargs)

    @classmethod
    def load(cls, embedding_dim: int, filepath: Path | None = None) -> "VAE":
        if filepath is None:
            filepath = MODELS_DIR / f"{cls.MODEL_NAME}_dim{embedding_dim}.keras"
        return keras.models.load_model(filepath)


def run(embedding_dim: int = 32, beta: float = 1e-3, epochs: int = 10, batch_size: int = 128):
    x_train, _, x_test, y_test = load_mnist()

    model = VAE(embedding_dim, beta=beta)
    model.compile(optimizer="adam", loss="mse")
    model.summary()
    model.fit(
        x_train, x_train,
        validation_data=(x_test, x_test),
        epochs=epochs,
        batch_size=batch_size,
    )
    model.save()
    evaluate_model(model, x_test, y_test)


if __name__ == "__main__":
    run()
