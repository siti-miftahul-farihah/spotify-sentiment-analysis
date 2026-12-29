

from __future__ import annotations

from collections.abc import Callable, Iterable

from .bilstm_attention import (
    BiLSTMAttentionPredictor,
    MODEL_NAME as BILSTM_MODEL_NAME,
)
from .common import PredictionResult
from .indobert import (
    IndoBERTPredictor,
    MODEL_NAME as INDOBERT_MODEL_NAME,
)

PredictorType = BiLSTMAttentionPredictor | IndoBERTPredictor

_PREDICTOR_FACTORIES: dict[str, Callable[[], PredictorType]] = {
    BILSTM_MODEL_NAME: BiLSTMAttentionPredictor,
    INDOBERT_MODEL_NAME: IndoBERTPredictor,
}
AVAILABLE_MODELS: tuple[str, ...] = tuple(_PREDICTOR_FACTORIES)


def _validate_model_name(model_name: str) -> str:
    if not isinstance(model_name, str):
        raise TypeError(
            f"Nama model harus berupa str, ditemukan {type(model_name).__name__}."
        )
    if model_name not in _PREDICTOR_FACTORIES:
        available = ", ".join(AVAILABLE_MODELS)
        raise ValueError(
            f"Model tidak dikenal: {model_name!r}. Model tersedia: {available}."
        )
    return model_name


class ModelRegistry:
    """Registry predictor dengan cache instance dan lazy loading model.

    ``get_predictor()`` hanya membuat objek predictor untuk nama model yang
    diminta. Checkpoint dan framework berat tetap belum dimuat sampai method
    ``predict()``, ``predict_batch()``, atau ``load()`` pada predictor dipanggil.
    """

    def __init__(self) -> None:
        self._predictors: dict[str, PredictorType] = {}

    def available_models(self) -> list[str]:
        """Kembalikan daftar nama model yang terdaftar."""
        return list(AVAILABLE_MODELS)

    def get_predictor(self, model_name: str) -> PredictorType:
        """Ambil predictor berdasarkan nama model.

        Predictor dibuat sekali per nama model lalu digunakan kembali dari
        cache registry. Method ini belum memuat checkpoint atau framework.
        """
        validated_name = _validate_model_name(model_name)
        predictor = self._predictors.get(validated_name)
        if predictor is None:
            predictor = _PREDICTOR_FACTORIES[validated_name]()
            self._predictors[validated_name] = predictor
        return predictor

    def predict(self, model_name: str, text: str) -> PredictionResult:
        """Prediksi satu teks menggunakan predictor model terpilih."""
        predictor = self.get_predictor(model_name)
        return predictor.predict(text)

    def predict_batch(
        self,
        model_name: str,
        texts: Iterable[str],
    ) -> list[PredictionResult]:
        """Prediksi batch teks menggunakan predictor model terpilih."""
        predictor = self.get_predictor(model_name)
        return predictor.predict_batch(texts)


_DEFAULT_REGISTRY = ModelRegistry()


def available_models() -> list[str]:
    """Kembalikan daftar nama model dari registry default."""
    return _DEFAULT_REGISTRY.available_models()


def get_predictor(model_name: str) -> PredictorType:
    """Ambil predictor dari registry default berdasarkan nama model."""
    return _DEFAULT_REGISTRY.get_predictor(model_name)


def predict(model_name: str, text: str) -> PredictionResult:
    """Prediksi satu teks melalui registry default."""
    return _DEFAULT_REGISTRY.predict(model_name, text)


def predict_batch(
    model_name: str,
    texts: Iterable[str],
) -> list[PredictionResult]:
    """Prediksi batch teks melalui registry default."""
    return _DEFAULT_REGISTRY.predict_batch(model_name, texts)


__all__ = [
    "AVAILABLE_MODELS",
    "ModelRegistry",
    "available_models",
    "get_predictor",
    "predict",
    "predict_batch",
]
