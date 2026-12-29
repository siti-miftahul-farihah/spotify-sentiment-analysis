

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LABELS: tuple[str, str, str] = ("negative", "neutral", "positive")
EXPECTED_LABEL_MAPPING: dict[str, int] = {
    "negative": 0,
    "neutral": 1,
    "positive": 2,
}

_PROBABILITY_SUM_TOLERANCE = 1e-4


def validate_label_mapping(mapping: Mapping[str, Any]) -> dict[str, int]:
    """Validasi label mapping dan kembalikan dalam urutan kelas yang benar."""
    if not isinstance(mapping, Mapping):
        raise TypeError("Label mapping harus berupa mapping/objek JSON.")

    missing = [label for label in LABELS if label not in mapping]
    extra = sorted(str(key) for key in mapping if key not in EXPECTED_LABEL_MAPPING)
    if missing or extra:
        raise ValueError(
            "Label mapping tidak sesuai. "
            f"Key hilang={missing}, key tidak dikenal={extra}."
        )

    normalized: dict[str, int] = {}
    for label in LABELS:
        value = mapping[label]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(
                f"ID untuk label {label!r} harus berupa integer, "
                f"ditemukan {type(value).__name__}."
            )
        expected_id = EXPECTED_LABEL_MAPPING[label]
        if value != expected_id:
            raise ValueError(
                f"ID untuk label {label!r} harus {expected_id}, ditemukan {value}."
            )
        normalized[label] = value

    return normalized


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Key duplikat dalam label mapping: {key!r}.")
        result[key] = value
    return result


def load_label_mapping(path: str | Path) -> dict[str, int]:
    """Muat dan validasi label mapping JSON dari artefak project."""
    mapping_path = Path(path)
    if not mapping_path.is_file():
        raise FileNotFoundError(f"File label mapping tidak ditemukan: {mapping_path}")

    try:
        payload = json.loads(
            mapping_path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Label mapping bukan JSON yang valid: {mapping_path}"
        ) from exc

    return validate_label_mapping(payload)


def validate_text(text: str) -> str:
    """Pastikan satu teks tidak kosong tanpa mengubah isi teks."""
    if not isinstance(text, str):
        raise TypeError(f"Teks input harus berupa str, ditemukan {type(text).__name__}.")
    if not text.strip():
        raise ValueError("Teks input tidak boleh kosong atau hanya berisi whitespace.")
    return text


def validate_texts(texts: Iterable[str]) -> list[str]:
    """Validasi kumpulan teks dan pertahankan isi asli setiap teks."""
    if isinstance(texts, (str, bytes)):
        raise TypeError("Parameter texts harus berupa kumpulan teks, bukan string tunggal.")

    try:
        items = list(texts)
    except TypeError as exc:
        raise TypeError("Parameter texts harus berupa iterable teks.") from exc

    if not items:
        raise ValueError("Daftar teks input tidak boleh kosong.")
    return [validate_text(text) for text in items]


def _validate_probability_value(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"Probabilitas untuk label {label!r} tidak boleh berupa bool.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"Probabilitas untuk label {label!r} harus berupa angka."
        ) from exc

    if not math.isfinite(number):
        raise ValueError(f"Probabilitas untuk label {label!r} harus finite.")
    if number < 0.0 or number > 1.0:
        raise ValueError(
            f"Probabilitas untuk label {label!r} harus berada pada rentang [0, 1]."
        )
    return number


def canonicalize_probabilities(
    probabilities: Mapping[str, float] | Iterable[float],
    label_mapping: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Kembalikan probabilitas dalam urutan label yang benar.

    Input dapat berupa mapping ``{label: probabilitas}`` atau vektor
    probabilitas berurutan sesuai label ID (negative, neutral, positive).
    """
    mapping = validate_label_mapping(
        EXPECTED_LABEL_MAPPING if label_mapping is None else label_mapping
    )
    ordered_labels = tuple(sorted(mapping, key=lambda label: mapping[label]))

    if isinstance(probabilities, Mapping):
        keys = set(probabilities.keys())
        expected_keys = set(ordered_labels)
        if keys != expected_keys:
            missing = sorted(expected_keys - keys)
            extra = sorted(str(key) for key in keys - expected_keys)
            raise ValueError(
                "Key probabilitas tidak sesuai. "
                f"Key hilang={missing}, key tidak dikenal={extra}."
            )
        raw_values = {label: probabilities[label] for label in ordered_labels}
    else:
        try:
            values = list(probabilities)
        except TypeError as exc:
            raise TypeError(
                "Probabilitas harus berupa mapping atau iterable angka."
            ) from exc
        if len(values) != len(ordered_labels):
            raise ValueError(
                f"Jumlah probabilitas harus {len(ordered_labels)}, "
                f"ditemukan {len(values)}."
            )
        raw_values = dict(zip(ordered_labels, values, strict=True))

    normalized: dict[str, float] = {}
    total = 0.0
    for label in ordered_labels:
        value = _validate_probability_value(raw_values[label], label)
        normalized[label] = value
        total += value

    if not math.isclose(
        total,
        1.0,
        rel_tol=0.0,
        abs_tol=_PROBABILITY_SUM_TOLERANCE,
    ):
        raise ValueError(
            "Jumlah seluruh probabilitas harus mendekati 1.0, "
            f"ditemukan {total:.8f}."
        )

    return normalized


@dataclass(frozen=True, slots=True)
class PredictionResult:
    """Struktur hasil prediksi yang konsisten untuk seluruh model."""

    label: str
    label_id: int
    confidence: float
    probabilities: dict[str, float]

    def __post_init__(self) -> None:
        if self.label not in LABELS:
            raise ValueError(f"Label prediksi tidak dikenal: {self.label!r}.")

        expected_id = EXPECTED_LABEL_MAPPING[self.label]
        if isinstance(self.label_id, bool) or not isinstance(self.label_id, int):
            raise TypeError("label_id harus berupa integer.")
        if self.label_id != expected_id:
            raise ValueError(
                f"label_id untuk {self.label!r} harus {expected_id}, "
                f"ditemukan {self.label_id}."
            )

        normalized = canonicalize_probabilities(self.probabilities)
        confidence = _validate_probability_value(self.confidence, "__confidence__")
        if not math.isclose(
            confidence,
            normalized[self.label],
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "confidence harus sama dengan probabilitas label yang diprediksi."
            )

        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "probabilities", normalized)


def build_prediction_result(
    probabilities: Mapping[str, float] | Iterable[float],
    label_mapping: Mapping[str, Any] | None = None,
) -> PredictionResult:
    """Bentuk PredictionResult dari vektor atau mapping probabilitas."""
    mapping = validate_label_mapping(
        EXPECTED_LABEL_MAPPING if label_mapping is None else label_mapping
    )
    normalized = canonicalize_probabilities(probabilities, mapping)

    # Urutan canonical adalah negative, neutral, positive; max memilih label
    # dengan ID terkecil jika terjadi seri probabilitas.
    label = max(normalized, key=lambda name: normalized[name])
    return PredictionResult(
        label=label,
        label_id=mapping[label],
        confidence=normalized[label],
        probabilities=normalized,
    )


__all__ = [
    "EXPECTED_LABEL_MAPPING",
    "LABELS",
    "PredictionResult",
    "build_prediction_result",
    "canonicalize_probabilities",
    "load_label_mapping",
    "validate_label_mapping",
    "validate_text",
    "validate_texts",
]
