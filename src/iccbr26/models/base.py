"""Shared CNN backbone, encoder, and decoder architectures."""

import keras


def build_backbone() -> keras.Model:
    """Build the shared CNN feature extractor.

    Architecture:
        (28, 28, 1)
        → Conv2D(16, 3×3) + ReLU + MaxPool  → (14, 14, 16)
        → Conv2D(32, 3×3) + ReLU + MaxPool  → (7, 7, 32)
        → Flatten                            → (1568,)

    Returns:
        A Keras Model mapping (28, 28, 1) → (1568,).
    """
    inputs = keras.Input(shape=(28, 28, 1))
    x = keras.layers.Conv2D(16, 3, padding="same", activation="relu")(inputs)
    x = keras.layers.MaxPooling2D()(x)
    x = keras.layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = keras.layers.MaxPooling2D()(x)
    outputs = keras.layers.Flatten()(x)
    return keras.Model(inputs, outputs, name="backbone")


def build_encoder(embedding_dim: int) -> keras.Model:
    """Build the encoder: backbone + projection to embedding space.

    Args:
        embedding_dim: Size of the output embedding vector.

    Returns:
        A Keras Model mapping (28, 28, 1) → (embedding_dim,).
    """
    backbone = build_backbone()
    inputs = backbone.input
    outputs = keras.layers.Dense(embedding_dim)(backbone.output)
    return keras.Model(inputs, outputs, name="encoder")


def build_decoder(embedding_dim: int) -> keras.Model:
    """Build the decoder symmetric to the encoder.

    Architecture:
        (embedding_dim,)
        → Dense(1568) → Reshape(7, 7, 32)
        → Conv2DTranspose(32, 3×3) + ReLU + UpSampling  → (14, 14, 32)
        → Conv2DTranspose(16, 3×3) + ReLU + UpSampling  → (28, 28, 16)
        → Conv2DTranspose(1,  3×3) + Sigmoid             → (28, 28, 1)

    Args:
        embedding_dim: Size of the input embedding vector.

    Returns:
        A Keras Model mapping (embedding_dim,) → (28, 28, 1).
    """
    inputs = keras.Input(shape=(embedding_dim,))
    x = keras.layers.Dense(7 * 7 * 32, activation="relu")(inputs)
    x = keras.layers.Reshape((7, 7, 32))(x)
    x = keras.layers.Conv2DTranspose(32, 3, padding="same", activation="relu")(x)
    x = keras.layers.UpSampling2D()(x)
    x = keras.layers.Conv2DTranspose(16, 3, padding="same", activation="relu")(x)
    x = keras.layers.UpSampling2D()(x)
    outputs = keras.layers.Conv2DTranspose(1, 3, padding="same", activation="sigmoid")(x)
    return keras.Model(inputs, outputs, name="decoder")
