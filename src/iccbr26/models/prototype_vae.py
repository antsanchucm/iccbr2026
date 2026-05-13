"""Prototype VAE: VAE with learnable class prototypes in the latent space.

Extends the VAE with K learnable prototype vectors (one per class).
A prototype alignment loss encourages each embedding to stay close to
the prototype of its class:

    total_loss = MSE  +  beta * KL  +  gamma * ||mu - prototype[y]||²

Training requires labels: model.fit((x_train, y_train), x_train, ...)
At inference, the encoder is used directly (labels not needed).
"""

from pathlib import Path

import keras
from keras import ops

from iccbr26.config import MODELS_DIR
from iccbr26.data.mnist import load_mnist
from iccbr26.evaluation.evaluate import evaluate_model
from iccbr26.models.base import build_decoder
from iccbr26.models.vae import build_vae_encoder


@keras.saving.register_keras_serializable(package="iccbr26")
class PrototypeVAE(keras.Model):
    """VAE with one learnable prototype per class."""

    MODEL_NAME = "prototype_vae"

    def __init__(
        self,
        embedding_dim: int,
        n_classes: int = 10,
        beta: float = 1e-3,
        gamma: float = 0.1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.embedding_dim = embedding_dim
        self.n_classes = n_classes
        self.beta = beta
        self.gamma = gamma
        self.encoder = build_vae_encoder(embedding_dim)
        self.decoder = build_decoder(embedding_dim)
        self.prototypes = self.add_weight(
            name="prototypes",
            shape=(n_classes, embedding_dim),
            initializer="glorot_uniform",
            trainable=True,
        )

    def get_config(self):
        return {
            "embedding_dim": self.embedding_dim,
            "n_classes":     self.n_classes,
            "beta":          self.beta,
            "gamma":         self.gamma,
        }

    def call(self, inputs, training=False):
        x, y = inputs

        mu, log_var = self.encoder(x, training=training)

        if training:
            eps = keras.random.normal(shape=ops.shape(mu))
            z = mu + eps * ops.exp(0.5 * log_var)
        else:
            z = mu

        x_reconstructed = self.decoder(z, training=training)

        # KL divergence loss
        kl_loss = -0.5 * ops.sum(
            1 + log_var - ops.square(mu) - ops.exp(log_var), axis=-1
        )
        self.add_loss(self.beta * ops.mean(kl_loss))

        # Prototype alignment loss
        proto = ops.take(self.prototypes, ops.cast(y, "int32"), axis=0)
        proto_loss = ops.mean(ops.mean(ops.square(mu - proto), axis=-1))
        self.add_loss(self.gamma * proto_loss)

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
    def load(cls, embedding_dim: int, filepath: Path | None = None) -> "PrototypeVAE":
        if filepath is None:
            filepath = MODELS_DIR / f"{cls.MODEL_NAME}_dim{embedding_dim}.keras"
        return keras.models.load_model(filepath)


def run(
    embedding_dim: int = 32,
    beta: float = 1e-3,
    gamma: float = 0.1,
    epochs: int = 10,
    batch_size: int = 128,
):
    x_train, y_train, x_test, y_test = load_mnist()

    model = PrototypeVAE(embedding_dim, beta=beta, gamma=gamma)
    model.compile(optimizer="adam", loss="mse")
    model.summary()
    model.fit(
        (x_train, y_train), x_train,
        validation_data=((x_test, y_test), x_test),
        epochs=epochs,
        batch_size=batch_size,
    )
    model.save()
    evaluate_model(model, x_test, y_test)


if __name__ == "__main__":
    run()
