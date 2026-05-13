"""MNIST classifier: shared encoder + softmax head."""

from pathlib import Path

import keras

from iccbr26.config import MODELS_DIR
from iccbr26.data import load_mnist
from iccbr26.evaluation.evaluate import evaluate_model
from iccbr26.models.base import build_encoder


@keras.saving.register_keras_serializable(package="iccbr26")
class Classifier(keras.Model):
    """Classification model: encoder + 10-class softmax head."""

    MODEL_NAME = "classifier"

    def __init__(self, embedding_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.embedding_dim = embedding_dim
        self.encoder = build_encoder(embedding_dim)
        self.head = keras.layers.Dense(10, activation="softmax")

    def get_config(self):
        return {"embedding_dim": self.embedding_dim}

    def call(self, x, training=False):
        return self.head(self.encoder(x, training=training))

    def get_encoder(self) -> keras.Model:
        return self.encoder

    def save(self, filepath: Path | None = None, **kwargs):
        if filepath is None:
            filepath = MODELS_DIR / f"{self.MODEL_NAME}_dim{self.embedding_dim}.keras"
        super().save(filepath, **kwargs)

    @classmethod
    def load(cls, embedding_dim: int, filepath: Path | None = None) -> "Classifier":
        if filepath is None:
            filepath = MODELS_DIR / f"{cls.MODEL_NAME}_dim{embedding_dim}.keras"
        return keras.models.load_model(filepath)


def run(embedding_dim: int = 32, epochs: int = 10, batch_size: int = 128):
    x_train, y_train, x_test, y_test = load_mnist()

    model = Classifier(embedding_dim)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()
    model.fit(
        x_train, y_train,
        validation_data=(x_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
    )
    model.save()
    evaluate_model(model, x_test, y_test)


if __name__ == "__main__":
    run()
