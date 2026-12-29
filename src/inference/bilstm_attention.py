from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .common import (
    PredictionResult,
    build_prediction_result,
    load_label_mapping,
    validate_text,
    validate_texts,
)

MODEL_NAME = "bilstm_attention"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "models" / "bilstm_attention"

MODEL_FILENAME = "best_model.keras"
CONFIG_FILENAME = "config.json"
VOCABULARY_FILENAME = "vocabulary.json"
LABEL_MAPPING_FILENAME = "label_mapping.json"

MAX_LENGTH = 64
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_ID = 0
UNK_ID = 1
NUM_CLASSES = 3


def _load_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"File artefak tidak ditemukan: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"File JSON tidak valid: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Isi file harus berupa objek JSON: {path}")
    return payload


def _is_exact_int(value: Any, expected: int) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value == expected


def _validate_special_tokens(
    special_tokens: Any,
    source: str,
) -> None:
    if not isinstance(special_tokens, Mapping):
        raise ValueError(f"special_tokens tidak ditemukan pada {source}.")

    expected = {
        "PAD": (PAD_TOKEN, PAD_ID),
        "UNK": (UNK_TOKEN, UNK_ID),
    }
    for key, (expected_token, expected_id) in expected.items():
        entry = special_tokens.get(key)
        if not isinstance(entry, Mapping):
            raise ValueError(f"special_tokens[{key!r}] tidak ditemukan pada {source}.")
        token = entry.get("token")
        token_id = entry.get("id")
        if token != expected_token:
            raise ValueError(
                f"Token {key} pada {source} harus {expected_token!r}, ditemukan {token!r}."
            )
        if not _is_exact_int(token_id, expected_id):
            raise ValueError(
                f"ID token {key} pada {source} harus {expected_id}, "
                f"ditemukan {token_id!r}."
            )


def _validate_config(config: Mapping[str, Any]) -> int:
    tokenizer = config.get("tokenizer")
    if not isinstance(tokenizer, Mapping):
        raise ValueError("Konfigurasi tokenizer tidak ditemukan.")
    if tokenizer.get("type") != "whitespace":
        raise ValueError("Tokenizer BiLSTM harus bertipe whitespace.")
    _validate_special_tokens(tokenizer.get("special_tokens"), CONFIG_FILENAME)

    vocab_size = tokenizer.get("vocabulary_size")
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError("vocabulary_size pada konfigurasi harus berupa integer positif.")

    sequence = config.get("sequence")
    if not isinstance(sequence, Mapping):
        raise ValueError("Konfigurasi sequence tidak ditemukan.")
    if not _is_exact_int(sequence.get("max_length"), MAX_LENGTH):
        raise ValueError(f"max_length harus {MAX_LENGTH}.")
    if sequence.get("padding") != "post":
        raise ValueError("Padding BiLSTM harus post.")
    if sequence.get("truncation") != "post":
        raise ValueError("Truncation BiLSTM harus post.")

    model = config.get("model")
    if not isinstance(model, Mapping):
        raise ValueError("Konfigurasi model tidak ditemukan.")
    expected_input = f"token_ids int32 (batch, {MAX_LENGTH})"
    if model.get("input") != expected_input:
        raise ValueError(f"Format input model harus {expected_input!r}.")
    if not _is_exact_int(model.get("dense_units"), NUM_CLASSES):
        raise ValueError(f"Jumlah unit dense harus {NUM_CLASSES}.")
    if model.get("output_activation") != "softmax":
        raise ValueError("Aktivasi output model harus softmax.")

    attention = model.get("attention")
    if (
        not isinstance(attention, Mapping)
        or attention.get("type") != "temporal_additive_attention"
        or attention.get("implementation")
        != "src/attention.py:TemporalAdditiveAttention"
    ):
        raise ValueError("Konfigurasi custom attention BiLSTM tidak sesuai.")

    return vocab_size


def _validate_vocabulary(
    vocabulary: Mapping[str, Any],
    expected_size: int,
) -> dict[str, int]:
    raw_mapping = vocabulary.get("token_to_id")
    if not isinstance(raw_mapping, Mapping) or not raw_mapping:
        raise ValueError("token_to_id pada vocabulary tidak ditemukan atau kosong.")

    token_to_id: dict[str, int] = {}
    seen_ids: set[int] = set()
    for token, token_id in raw_mapping.items():
        if not isinstance(token, str) or not token:
            raise ValueError("Token vocabulary harus berupa string tidak kosong.")
        if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            raise ValueError(f"ID token {token!r} harus berupa integer non-negatif.")
        if token_id in seen_ids:
            raise ValueError(f"ID token duplikat ditemukan: {token_id}.")
        token_to_id[token] = token_id
        seen_ids.add(token_id)

    if seen_ids != set(range(len(token_to_id))):
        raise ValueError("ID vocabulary harus kontigu dari 0 sampai N-1.")
    if token_to_id.get(PAD_TOKEN) != PAD_ID:
        raise ValueError(f"Token {PAD_TOKEN!r} harus memiliki ID {PAD_ID}.")
    if token_to_id.get(UNK_TOKEN) != UNK_ID:
        raise ValueError(f"Token {UNK_TOKEN!r} harus memiliki ID {UNK_ID}.")

    _validate_special_tokens(
        vocabulary.get("special_tokens"),
        VOCABULARY_FILENAME,
    )
    declared_size = vocabulary.get("vocabulary_size")
    if not _is_exact_int(declared_size, len(token_to_id)):
        raise ValueError(
            "vocabulary_size tidak sesuai dengan jumlah token_to_id: "
            f"{declared_size!r} != {len(token_to_id)}."
        )
    if len(token_to_id) != expected_size:
        raise ValueError(
            "Jumlah token vocabulary tidak sesuai konfigurasi: "
            f"{len(token_to_id)} != {expected_size}."
        )
    return token_to_id


class BiLSTMAttentionPredictor:
    """Predictor BiLSTM-Attention dengan lazy loading model Keras.

    Parameters
    ----------
    artifact_dir:
        Direktori artefak BiLSTM. Path relatif dihitung dari root project.
        Jika ``None``, digunakan ``models/bilstm_attention``.
    """

    def __init__(self, artifact_dir: str | Path | None = None) -> None:
        if artifact_dir is None:
            resolved_dir = DEFAULT_ARTIFACT_DIR
        else:
            candidate = Path(artifact_dir).expanduser()
            if not candidate.is_absolute():
                candidate = PROJECT_ROOT / candidate
            resolved_dir = candidate
        self.artifact_dir = resolved_dir.resolve()
        self.model_path = self.artifact_dir / MODEL_FILENAME
        self.config_path = self.artifact_dir / CONFIG_FILENAME
        self.vocabulary_path = self.artifact_dir / VOCABULARY_FILENAME
        self.label_mapping_path = self.artifact_dir / LABEL_MAPPING_FILENAME

        self._metadata_loaded = False
        self._model: Any | None = None
        self._token_to_id: dict[str, int] | None = None
        self._label_mapping: dict[str, int] | None = None
        self._max_length = MAX_LENGTH
        self._pad_id = PAD_ID
        self._unk_id = UNK_ID

    @property
    def is_loaded(self) -> bool:
        """True jika model Keras sudah dimuat."""
        return self._model is not None

    def load(self) -> BiLSTMAttentionPredictor:
        """Muat metadata dan model jika belum dimuat, lalu kembalikan predictor."""
        self._ensure_model_loaded()
        return self

    def _ensure_metadata_loaded(self) -> None:
        if self._metadata_loaded:
            return

        config = _load_json_object(self.config_path)
        expected_vocab_size = _validate_config(config)

        vocabulary = _load_json_object(self.vocabulary_path)
        token_to_id = _validate_vocabulary(vocabulary, expected_vocab_size)
        label_mapping = load_label_mapping(self.label_mapping_path)

        self._token_to_id = token_to_id
        self._label_mapping = label_mapping
        self._pad_id = token_to_id[PAD_TOKEN]
        self._unk_id = token_to_id[UNK_TOKEN]
        self._metadata_loaded = True

    def _ensure_model_loaded(self) -> None:
        if self._model is not None:
            return

        self._ensure_metadata_loaded()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Checkpoint model tidak ditemukan: {self.model_path}")

        # Import framework dan custom layer hanya saat model benar-benar dimuat.
        from tensorflow import keras

        from src.attention import TemporalAdditiveAttention

        model = keras.models.load_model(
            self.model_path,
            custom_objects={"TemporalAdditiveAttention": TemporalAdditiveAttention},
        )
        if len(model.inputs) != 1 or len(model.outputs) != 1:
            raise ValueError("Model BiLSTM harus memiliki satu input dan satu output.")
        if tuple(model.input_shape) != (None, MAX_LENGTH):
            raise ValueError(
                f"Bentuk input model tidak sesuai: {tuple(model.input_shape)}."
            )
        if tuple(model.output_shape) != (None, NUM_CLASSES):
            raise ValueError(
                f"Bentuk output model tidak sesuai: {tuple(model.output_shape)}."
            )
        attention_layers = [
            layer
            for layer in model.layers
            if isinstance(layer, TemporalAdditiveAttention)
        ]
        if len(attention_layers) != 1:
            raise ValueError(
                "Model harus memiliki tepat satu layer TemporalAdditiveAttention."
            )

        self._model = model

    def _encode_validated_texts(self, texts: list[str]) -> np.ndarray:
        self._ensure_metadata_loaded()
        if self._token_to_id is None:
            raise RuntimeError("Vocabulary belum berhasil dimuat.")

        encoded = np.full(
            (len(texts), self._max_length),
            self._pad_id,
            dtype=np.int32,
        )
        for row_index, text in enumerate(texts):
            # Sama dengan training: whitespace split, tanpa lowercase/normalisasi.
            token_ids = [
                self._token_to_id.get(token, self._unk_id)
                for token in text.split()
            ][: self._max_length]
            if token_ids:
                encoded[row_index, : len(token_ids)] = token_ids
        return encoded

    def encode_texts(self, texts: Iterable[str]) -> np.ndarray:
        """Validasi teks dan encode menjadi array int32 ``(n, 64)``.

        Metode ini hanya membutuhkan vocabulary dan tidak memuat model Keras.
        """
        validated = validate_texts(texts)
        return self._encode_validated_texts(validated)

    def predict(self, text: str) -> PredictionResult:
        """Prediksi satu teks mentah dan kembalikan ``PredictionResult``."""
        validated = validate_text(text)
        return self._predict_validated_texts([validated])[0]

    def predict_batch(self, texts: Iterable[str]) -> list[PredictionResult]:
        """Prediksi batch teks mentah dan kembalikan daftar ``PredictionResult``."""
        validated = validate_texts(texts)
        return self._predict_validated_texts(validated)

    def _predict_validated_texts(self, texts: list[str]) -> list[PredictionResult]:
        encoded = self._encode_validated_texts(texts)
        self._ensure_model_loaded()

        model = self._model
        label_mapping = self._label_mapping
        if model is None or label_mapping is None:
            raise RuntimeError("Model atau label mapping belum berhasil dimuat.")

        raw_output = model(encoded, training=False)
        if hasattr(raw_output, "numpy"):
            probabilities = raw_output.numpy()
        else:
            probabilities = np.asarray(raw_output)
        probabilities = np.asarray(probabilities)

        if probabilities.shape != (len(texts), NUM_CLASSES):
            raise ValueError(
                "Bentuk probabilitas model tidak sesuai: "
                f"{probabilities.shape} != {(len(texts), NUM_CLASSES)}."
            )

        # Output model sudah berupa probabilitas softmax; jangan softmax lagi.
        return [
            build_prediction_result(row, label_mapping)
            for row in probabilities
        ]


__all__ = [
    "BiLSTMAttentionPredictor",
    "DEFAULT_ARTIFACT_DIR",
    "MODEL_NAME",
]
