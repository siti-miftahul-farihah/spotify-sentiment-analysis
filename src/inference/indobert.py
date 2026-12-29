
from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .common import (
    EXPECTED_LABEL_MAPPING,
    PredictionResult,
    build_prediction_result,
    load_label_mapping,
    validate_text,
    validate_texts,
)

MODEL_NAME = "indobert"
HF_REPO_ID = "ice-00/spotify-sentiment-models"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "models" / "indobert"
DEFAULT_CHECKPOINT_DIR = DEFAULT_ARTIFACT_DIR / "best_model"

BEST_MODEL_DIRNAME = "best_model"
CONFIG_FILENAME = "config.json"
REMOTE_CONFIG_FILENAME = "artifact_config.json"
LABEL_MAPPING_FILENAME = "label_mapping.json"

REQUIRED_CHECKPOINT_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
)

REMOTE_REQUIRED_FILES = (
    REMOTE_CONFIG_FILENAME,
    LABEL_MAPPING_FILENAME,
    *REQUIRED_CHECKPOINT_FILES,
)

MAX_LENGTH = 128
NUM_CLASSES = 3

EXPECTED_ID2LABEL: dict[int, str] = {
    class_id: label
    for label, class_id in EXPECTED_LABEL_MAPPING.items()
}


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
    return (
        not isinstance(value, bool)
        and isinstance(value, int)
        and value == expected
    )


def _normalize_id2label(raw_mapping: Any) -> dict[int, str]:
    if not isinstance(raw_mapping, Mapping):
        raise ValueError("id2label harus berupa mapping.")

    normalized: dict[int, str] = {}

    for raw_id, label in raw_mapping.items():
        if isinstance(raw_id, bool):
            raise ValueError("ID kelas pada id2label tidak boleh berupa bool.")

        try:
            class_id = int(raw_id)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"ID kelas id2label tidak valid: {raw_id!r}."
            ) from exc

        if not isinstance(label, str):
            raise ValueError("Nama label pada id2label harus berupa string.")

        if class_id in normalized:
            raise ValueError(
                f"ID kelas duplikat pada id2label: {class_id}."
            )

        normalized[class_id] = label

    return normalized


def _normalize_label2id(raw_mapping: Any) -> dict[str, int]:
    if not isinstance(raw_mapping, Mapping):
        raise ValueError("label2id harus berupa mapping.")

    normalized: dict[str, int] = {}

    for label, class_id in raw_mapping.items():
        if not isinstance(label, str):
            raise ValueError("Nama label pada label2id harus berupa string.")

        if isinstance(class_id, bool) or not isinstance(class_id, int):
            raise ValueError(
                f"ID untuk label {label!r} harus berupa integer."
            )

        normalized[label] = class_id

    return normalized


def _validate_label_mappings(id2label: Any, label2id: Any) -> None:
    if _normalize_id2label(id2label) != EXPECTED_ID2LABEL:
        raise ValueError(
            "Mapping id2label tidak sesuai ketentuan project."
        )

    if _normalize_label2id(label2id) != EXPECTED_LABEL_MAPPING:
        raise ValueError(
            "Mapping label2id tidak sesuai ketentuan project."
        )


def _validate_artifact_config(config: Mapping[str, Any]) -> int:
    tokenizer = config.get("tokenizer")

    if not isinstance(tokenizer, Mapping):
        raise ValueError("Konfigurasi tokenizer tidak ditemukan.")

    if tokenizer.get("class") != "BertTokenizer":
        raise ValueError(
            "Tokenizer IndoBERT harus bertipe BertTokenizer."
        )

    vocab_size = tokenizer.get("vocabulary_size")

    if (
        isinstance(vocab_size, bool)
        or not isinstance(vocab_size, int)
        or vocab_size <= 0
    ):
        raise ValueError(
            "vocabulary_size pada konfigurasi harus berupa integer positif."
        )

    sequence = config.get("sequence")

    if not isinstance(sequence, Mapping):
        raise ValueError("Konfigurasi sequence tidak ditemukan.")

    if not _is_exact_int(sequence.get("max_length"), MAX_LENGTH):
        raise ValueError(f"max_length harus {MAX_LENGTH}.")

    if sequence.get("padding") != "max_length":
        raise ValueError("Padding IndoBERT harus max_length.")

    if sequence.get("truncation") is not True:
        raise ValueError("Truncation IndoBERT harus aktif.")

    model = config.get("model")

    if not isinstance(model, Mapping):
        raise ValueError("Konfigurasi model tidak ditemukan.")

    if not _is_exact_int(model.get("num_labels"), NUM_CLASSES):
        raise ValueError(f"Jumlah kelas model harus {NUM_CLASSES}.")

    _validate_label_mappings(
        model.get("id2label"),
        model.get("label2id"),
    )

    return vocab_size


def _validate_checkpoint_config(checkpoint_config: Any) -> None:
    num_labels = getattr(checkpoint_config, "num_labels", None)

    if not _is_exact_int(num_labels, NUM_CLASSES):
        raise ValueError(
            f"num_labels checkpoint harus {NUM_CLASSES}, "
            f"ditemukan {num_labels!r}."
        )

    _validate_label_mappings(
        getattr(checkpoint_config, "id2label", None),
        getattr(checkpoint_config, "label2id", None),
    )


class IndoBERTPredictor:
    """Predictor IndoBERT dengan lazy loading tokenizer dan model PyTorch."""

    def __init__(self, artifact_dir: str | Path | None = None) -> None:
        if artifact_dir is None:
            resolved_dir = DEFAULT_ARTIFACT_DIR
        else:
            candidate = Path(artifact_dir).expanduser()

            if not candidate.is_absolute():
                candidate = PROJECT_ROOT / candidate

            resolved_dir = candidate

        self.artifact_dir = resolved_dir.resolve()
        self.checkpoint_dir = self.artifact_dir / BEST_MODEL_DIRNAME
        self.config_path = self.artifact_dir / CONFIG_FILENAME
        self.label_mapping_path = (
            self.artifact_dir / LABEL_MAPPING_FILENAME
        )

        self._metadata_loaded = False
        self._expected_vocab_size: int | None = None
        self._label_mapping: dict[str, int] | None = None
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._device: Any | None = None

    @property
    def is_loaded(self) -> bool:
        return (
            self._model is not None
            and self._tokenizer is not None
        )

    @property
    def device(self) -> str | None:
        return None if self._device is None else str(self._device)

    def load(self) -> IndoBERTPredictor:
        self._ensure_model_loaded()
        return self

    def _get_hf_token(self) -> str | None:
        token = os.environ.get("HF_TOKEN")

        if token:
            return token

        try:
            import streamlit as st

            token = st.secrets.get("HF_TOKEN")
            if token:
                return str(token)
        except Exception:
            pass

        return None

    def _local_artifacts_complete(self) -> bool:
        required_paths = (
            self.config_path,
            self.label_mapping_path,
            *(
                self.checkpoint_dir / filename
                for filename in REQUIRED_CHECKPOINT_FILES
            ),
        )

        return all(path.is_file() for path in required_paths)

    def _ensure_artifacts_available(self) -> None:
        if self._local_artifacts_complete():
            return

        token = self._get_hf_token()

        if not token:
            raise RuntimeError(
                "HF_TOKEN belum tersedia. Tambahkan token Hugging Face "
                "Read pada Streamlit Secrets."
            )

        try:
            from huggingface_hub import snapshot_download

            downloaded_dir = snapshot_download(
                repo_id=HF_REPO_ID,
                token=token,
                allow_patterns=list(REMOTE_REQUIRED_FILES),
            )

        except Exception as exc:
            raise RuntimeError(
                "Gagal mengunduh artefak IndoBERT dari Hugging Face. "
                "Periksa HF_TOKEN dan akses repository."
            ) from exc

        downloaded_path = Path(downloaded_dir)

        missing_files = [
            filename
            for filename in REMOTE_REQUIRED_FILES
            if not (downloaded_path / filename).is_file()
        ]

        if missing_files:
            raise FileNotFoundError(
                "Artefak IndoBERT dari Hugging Face tidak lengkap: "
                + ", ".join(missing_files)
            )

        self.artifact_dir = downloaded_path
        self.checkpoint_dir = downloaded_path
        self.config_path = downloaded_path / REMOTE_CONFIG_FILENAME
        self.label_mapping_path = (
            downloaded_path / LABEL_MAPPING_FILENAME
        )

    def _ensure_metadata_loaded(self) -> None:
        if self._metadata_loaded:
            return

        self._ensure_artifacts_available()

        config = _load_json_object(self.config_path)
        expected_vocab_size = _validate_artifact_config(config)
        label_mapping = load_label_mapping(
            self.label_mapping_path
        )

        self._expected_vocab_size = expected_vocab_size
        self._label_mapping = label_mapping
        self._metadata_loaded = True

    def _ensure_model_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return

        self._ensure_metadata_loaded()

        if (
            self._expected_vocab_size is None
            or self._label_mapping is None
        ):
            raise RuntimeError(
                "Metadata IndoBERT belum berhasil dimuat."
            )

        if not self.checkpoint_dir.is_dir():
            raise FileNotFoundError(
                "Direktori checkpoint tidak ditemukan: "
                f"{self.checkpoint_dir}"
            )

        for filename in REQUIRED_CHECKPOINT_FILES:
            file_path = self.checkpoint_dir / filename

            if not file_path.is_file():
                raise FileNotFoundError(
                    f"File checkpoint tidak ditemukan: {file_path}"
                )

        import torch
        from transformers import (
            AutoConfig,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        checkpoint_path = str(self.checkpoint_dir)

        checkpoint_config = AutoConfig.from_pretrained(
            checkpoint_path,
            local_files_only=True,
        )

        _validate_checkpoint_config(checkpoint_config)

        tokenizer = AutoTokenizer.from_pretrained(
            checkpoint_path,
            local_files_only=True,
        )

        if tokenizer.pad_token_id is None:
            raise ValueError(
                "Tokenizer checkpoint tidak memiliki pad_token_id."
            )

        if len(tokenizer) != self._expected_vocab_size:
            raise ValueError(
                "Ukuran vocabulary tokenizer tidak sesuai konfigurasi: "
                f"{len(tokenizer)} != {self._expected_vocab_size}."
            )

        model = AutoModelForSequenceClassification.from_pretrained(
            checkpoint_path,
            config=checkpoint_config,
            local_files_only=True,
        )

        _validate_checkpoint_config(model.config)

        classifier = getattr(model, "classifier", None)

        if classifier is None or not _is_exact_int(
            getattr(classifier, "out_features", None),
            NUM_CLASSES,
        ):
            raise ValueError(
                "Classifier checkpoint harus memiliki 3 kelas."
            )

        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        model.to(device)
        model.eval()

        self._tokenizer = tokenizer
        self._model = model
        self._device = device

    def predict(self, text: str) -> PredictionResult:
        validated = validate_text(text)
        return self._predict_validated_texts([validated])[0]

    def predict_batch(
        self,
        texts: Iterable[str],
    ) -> list[PredictionResult]:
        validated = validate_texts(texts)
        return self._predict_validated_texts(validated)

    def _predict_validated_texts(
        self,
        texts: list[str],
    ) -> list[PredictionResult]:
        self._ensure_model_loaded()

        import torch

        tokenizer = self._tokenizer
        model = self._model
        device = self._device
        label_mapping = self._label_mapping

        if (
            tokenizer is None
            or model is None
            or device is None
            or label_mapping is None
        ):
            raise RuntimeError(
                "Model atau tokenizer IndoBERT belum berhasil dimuat."
            )

        encoded = tokenizer(
            texts,
            add_special_tokens=True,
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        if (
            "input_ids" not in encoded
            or "attention_mask" not in encoded
        ):
            raise RuntimeError(
                "Tokenizer tidak menghasilkan input_ids/attention_mask."
            )

        input_ids = encoded["input_ids"].to(
            device=device,
            dtype=torch.long,
        )

        attention_mask = encoded["attention_mask"].to(
            device=device,
            dtype=torch.long,
        )

        expected_shape = (len(texts), MAX_LENGTH)

        if tuple(input_ids.shape) != expected_shape:
            raise ValueError(
                "Bentuk input_ids tidak sesuai: "
                f"{tuple(input_ids.shape)} != {expected_shape}."
            )

        if tuple(attention_mask.shape) != expected_shape:
            raise ValueError(
                "Bentuk attention_mask tidak sesuai: "
                f"{tuple(attention_mask.shape)} != {expected_shape}."
            )

        model.eval()

        with torch.inference_mode():
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )

            logits = outputs.logits.float()
            probability_tensor = torch.softmax(
                logits,
                dim=-1,
            )

            if tuple(probability_tensor.shape) != (
                len(texts),
                NUM_CLASSES,
            ):
                raise ValueError(
                    "Bentuk probabilitas model tidak sesuai: "
                    f"{tuple(probability_tensor.shape)} != "
                    f"{(len(texts), NUM_CLASSES)}."
                )

            probabilities = probability_tensor.cpu().tolist()

        return [
            build_prediction_result(row, label_mapping)
            for row in probabilities
        ]


__all__ = [
    "DEFAULT_ARTIFACT_DIR",
    "DEFAULT_CHECKPOINT_DIR",
    "IndoBERTPredictor",
    "MODEL_NAME",
]
