"""Autoencoder: shared encoder + symmetric decoder."""

from pathlib import Path

import keras

from iccbr26.config import MODELS_DIR
from iccbr26.data import load_mnist
from iccbr26.evaluation.evaluate import evaluate_model
from iccbr26.models.base import build_decoder, build_encoder


@keras.saving.register_keras_serializable(package="iccbr26")
class Autoencoder(keras.Model):
    """Autoencoder: encoder compresses input, decoder reconstructs it."""

    MODEL_NAME = "autoencoder"

    def __init__(self, embedding_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.embedding_dim = embedding_dim
        self.encoder = build_encoder(embedding_dim)
        self.decoder = build_decoder(embedding_dim)

    def get_config(self):
        return {"embedding_dim": self.embedding_dim}

    def call(self, x, training=False):
        return self.decoder(self.encoder(x, training=training), training=training)

    def get_encoder(self) -> keras.Model:
        return self.encoder

    def get_decoder(self) -> keras.Model:
        return self.decoder

    def save(self, filepath: Path | None = None, **kwargs):
        if filepath is None:
            filepath = MODELS_DIR / f"{self.MODEL_NAME}_dim{self.embedding_dim}.keras"
        super().save(filepath, **kwargs)

    @classmethod
    def load(cls, embedding_dim: int, filepath: Path | None = None) -> "Autoencoder":
        if filepath is None:
            filepath = MODELS_DIR / f"{cls.MODEL_NAME}_dim{embedding_dim}.keras"
        return keras.models.load_model(filepath)


def run(embedding_dim: int = 32, epochs: int = 10, batch_size: int = 128):
    x_train, _, x_test, y_test = load_mnist()

    model = Autoencoder(embedding_dim)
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
