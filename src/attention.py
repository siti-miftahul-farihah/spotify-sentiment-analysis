
from __future__ import annotations

import keras
from keras import layers, ops


@keras.saving.register_keras_serializable(
    package="spotify_sentiment", name="TemporalAdditiveAttention"
)
class TemporalAdditiveAttention(layers.Layer):
    """Additive attention pooling pada sumbu waktu.

    Parameters
    ----------
    units:
        Dimensi ruang attention (hidden projection). Nilai default 64.

    Input shape
    -----------
    ``(batch, timesteps, features)``

    Output shape
    ------------
    ``(batch, features)``, yaitu vektor konteks hasil rata-rata berbobot dari
    seluruh timestep yang valid.
    """

    def __init__(self, units: int = 64, **kwargs):
        super().__init__(**kwargs)
        units = int(units)
        if units <= 0:
            raise ValueError("units harus berupa bilangan bulat positif.")
        self.units = units
        # Agar Keras meneruskan mask dari Embedding/BiLSTM ke method call().
        self.supports_masking = True

    def build(self, input_shape):
        feature_dim = int(input_shape[-1])
        self.W = self.add_weight(
            name="W",
            shape=(feature_dim, self.units),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.b = self.add_weight(
            name="b",
            shape=(self.units,),
            initializer="zeros",
            trainable=True,
        )
        self.v = self.add_weight(
            name="v",
            shape=(self.units, 1),
            initializer="glorot_uniform",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs, mask=None):
        # inputs: (batch, timesteps, features)
        projected = ops.matmul(inputs, self.W) + self.b
        scores = ops.squeeze(ops.matmul(ops.tanh(projected), self.v), axis=-1)
        # scores: (batch, timesteps)

        if mask is not None:
            mask = ops.cast(mask, "bool")
            mask_float = ops.cast(mask, scores.dtype)
            # Posisi padding diberi skor sangat kecil sebelum softmax.
            scores = scores - (1.0 - mask_float) * 1e9

        weights = ops.softmax(scores, axis=-1)
        weights = ops.expand_dims(weights, axis=-1)
        return ops.sum(inputs * weights, axis=1)

    def compute_mask(self, inputs, mask=None):
        # Output adalah satu vektor konteks per contoh, tanpa sumbu waktu.
        return None

    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units})
        return config
