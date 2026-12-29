#!/usr/bin/env python3


from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import platform
import re
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "raw" / "ulasan_com.spotify.music.csv"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

EXPECTED_INPUT_SHA256 = (
    "acf050c69826c183b727f8ff2e75dfff530fd77fba9317e756c4759a38f76752"
)
EXPECTED_INPUT_HEADER = (
    "Nama User",
    "Ulasan",
    "Rating",
    "Tanggal",
    "Likes",
    "Versi App",
)

PIPELINE_VERSION = "spotify-preprocessing-v1"
LABEL_MAPPING: dict[str, int] = {"negative": 0, "neutral": 1, "positive": 2}
RATING_TO_LABEL: dict[int, str] = {
    1: "negative",
    2: "negative",
    3: "neutral",
    4: "positive",
    5: "positive",
}
VALID_RATING_TEXT = frozenset({"1", "2", "3", "4", "5"})

NORMALIZATION_PATTERN = re.compile(r"[^0-9a-z]+")
TIMESTAMP_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")
MIN_TOKENS = 2

PLACEHOLDER_VALUES = (
    "",
    "null",
    "none",
    "na",
    "n a",
    "-",
    "--",
    "tes",
    "test",
    "testing",
    "coba",
    "ok",
    "okay",
    "ya",
    "tidak",
    "no",
    "x",
    "xx",
    "xxx",
    "...",
    "0",
)
PLACEHOLDERS = frozenset(PLACEHOLDER_VALUES)

SHINGLE_SIZE = 5
MINHASH_COUNT = 16
MINHASH_PRIME = (1 << 61) - 1
MINHASH_SEED = "spotify-uap-minhash-v1"
MINHASH_PERSON = b"spot-minhash-v1"

LSH_BANDS = 4
LSH_ROWS_PER_BAND = 4
JACCARD_THRESHOLD_NUMERATOR = 17
JACCARD_THRESHOLD_DENOMINATOR = 20

TRAIN_END = datetime(2025, 3, 31, 23, 59, 59)
VALIDATION_START = datetime(2025, 4, 1, 0, 0, 0)
VALIDATION_END = datetime(2025, 8, 31, 23, 59, 59)
TEST_START = datetime(2025, 9, 1, 0, 0, 0)
SPLIT_NAMES = ("train", "validation", "test")
PERIOD_ORDER = {"train": 0, "validation": 1, "test": 2}

TIMESTAMP_OUTPUT_FORMAT = "%Y-%m-%d %H:%M:%S"

SPLIT_FIELDS = ("review_id", "text", "label", "label_id", "cluster_id")
FORBIDDEN_SPLIT_FIELDS = frozenset(
    {"Nama User", "text_norm", "Rating", "Tanggal", "Likes", "Versi App"}
)

LINEAGE_FIELDS = (
    "review_id",
    "source_row",
    "text",
    "text_norm",
    "rating",
    "label",
    "label_id",
    "review_date",
    "exact_group_id",
    "exact_group_size",
    "exact_group_min_date",
    "exact_group_max_date",
    "exact_group_kept_review_id",
    "drop_stage",
    "drop_reason",
    "cluster_id",
    "cluster_size",
    "raw_row_count",
    "min_review_date",
    "max_review_date",
    "cluster_anchor_date",
    "cluster_decision",
    "cluster_final_review_id",
    "final_status",
    "final_kept_review_id",
    "split",
)

CLUSTER_FIELDS = (
    "cluster_id",
    "member_group_ids",
    "member_review_ids",
    "cluster_size",
    "raw_row_count",
    "label_set",
    "is_mixed",
    "min_review_date",
    "max_review_date",
    "cluster_anchor_date",
    "decision",
    "kept_review_id",
    "split",
)


class PreprocessingError(RuntimeError):
    """Base error for fail-closed preprocessing failures."""


class InputHashMismatchError(PreprocessingError):
    """Raised when the input byte hash differs from the approved dataset."""


class IdCollisionError(PreprocessingError):
    """Raised when two different groups/clusters receive the same truncated ID."""


class ValidationError(PreprocessingError):
    """Raised when a pipeline invariant fails."""


@dataclass(slots=True)
class InputInfo:
    display_path: str
    size_bytes: int
    sha256: str


@dataclass(slots=True)
class RowRecord:
    review_id: str
    source_row: int
    text: str
    text_norm: str
    rating: int
    label: str
    label_id: int
    review_date: datetime
    exact_group_id: str | None = None
    exact_group_size: int | None = None
    exact_group_min_date: datetime | None = None
    exact_group_max_date: datetime | None = None
    exact_group_kept_review_id: str | None = None
    drop_stage: str | None = None
    drop_reason: str | None = None
    cluster_id: str | None = None
    cluster_size: int | None = None
    raw_row_count: int | None = None
    min_review_date: datetime | None = None
    max_review_date: datetime | None = None
    cluster_anchor_date: datetime | None = None
    cluster_decision: str | None = None
    cluster_final_review_id: str | None = None
    final_status: str = ""
    final_kept_review_id: str | None = None
    split: str | None = None


@dataclass(slots=True)
class ExactGroup:
    group_id: str
    text_norm: str
    row_indices: list[int] = field(default_factory=list)
    labels: tuple[str, ...] = ()
    label: str | None = None
    min_date: datetime | None = None
    max_date: datetime | None = None
    canonical_index: int | None = None
    canonical_review_id: str | None = None

    @property
    def size(self) -> int:
        return len(self.row_indices)


@dataclass(slots=True)
class ClusterRecord:
    cluster_id: str
    member_group_ids: tuple[str, ...]
    member_review_ids: tuple[str, ...]
    cluster_size: int
    raw_row_count: int
    label_set: tuple[str, ...]
    is_mixed: bool
    min_review_date: datetime
    max_review_date: datetime
    cluster_anchor_date: datetime
    decision: str
    kept_review_id: str | None
    split: str | None


def format_timestamp(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.strftime(TIMESTAMP_OUTPUT_FORMAT)


def manifest_relative_path(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.name


def parse_review_timestamp(value: str) -> datetime:
    if not TIMESTAMP_PATTERN.fullmatch(value):
        raise ValueError("Tanggal must use YYYY-MM-DD HH:MM:SS")
    parsed = datetime.strptime(value, TIMESTAMP_OUTPUT_FORMAT)
    if parsed.strftime(TIMESTAMP_OUTPUT_FORMAT) != value:
        raise ValueError("Tanggal is not a canonical timestamp")
    return parsed


def normalize_text(raw_text: str) -> str:
    """Apply the approved NFKC + casefold + ASCII alphanumeric normalization."""
    text = unicodedata.normalize("NFKC", raw_text or "")
    text = text.casefold()
    text = NORMALIZATION_PATTERN.sub(" ", text)
    return text.strip()


def period_for_timestamp(value: datetime) -> str:
    """Map a timestamp to the approved nominal period / cluster split."""
    if value <= TRAIN_END:
        return "train"
    if VALIDATION_START <= value <= VALIDATION_END:
        return "validation"
    if value >= TEST_START:
        return "test"
    raise ValidationError(f"Timestamp falls in a split gap: {value!r}")


def split_for_anchor(anchor: datetime) -> str:
    return period_for_timestamp(anchor)


def make_exact_group_id(text_norm: str) -> str:
    digest = hashlib.sha256(text_norm.encode("utf-8")).hexdigest()
    return "eg_" + digest[:16]


def make_cluster_id(member_review_ids: tuple[str, ...]) -> str:
    payload = "|".join(member_review_ids).encode("utf-8")
    return "cl_" + hashlib.sha256(payload).hexdigest()[:16]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_and_validate_input(
    input_path: Path, expected_sha256: str
) -> tuple[list[RowRecord], InputInfo]:
    """Hash exact bytes first, then parse those same verified bytes."""
    if not input_path.is_file():
        raise PreprocessingError(f"Input dataset not found: {input_path}")

    raw_bytes = input_path.read_bytes()
    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha256 != expected_sha256:
        raise InputHashMismatchError(
            "Input SHA-256 mismatch: "
            f"expected={expected_sha256}, actual={actual_sha256}"
        )

    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise PreprocessingError("Input is not valid UTF-8") from exc

    reader = csv.reader(io.StringIO(decoded, newline=""))
    try:
        header = next(reader)
    except StopIteration as exc:
        raise PreprocessingError("Input CSV is empty") from exc
    if tuple(header) != EXPECTED_INPUT_HEADER:
        raise PreprocessingError("Input CSV header does not match the approved schema")

    rows: list[RowRecord] = []
    for source_row, fields in enumerate(reader, start=1):
        if len(fields) != len(EXPECTED_INPUT_HEADER):
            raise PreprocessingError(
                f"Row {source_row} has {len(fields)} fields; expected 6"
            )
        raw_rating = fields[2]
        if raw_rating not in VALID_RATING_TEXT:
            raise PreprocessingError(f"Invalid Rating at data row {source_row}")
        rating = int(raw_rating)
        try:
            review_date = parse_review_timestamp(fields[3])
        except ValueError as exc:
            raise PreprocessingError(f"Invalid Tanggal at data row {source_row}") from exc

        # fields[0] (Nama User), fields[4] (Likes), fields[5] (Versi App) are not stored.
        text = fields[1]
        text_norm = normalize_text(text)
        label = RATING_TO_LABEL[rating]
        row = RowRecord(
            review_id=f"sp_{source_row:06d}",
            source_row=source_row,
            text=text,
            text_norm=text_norm,
            rating=rating,
            label=label,
            label_id=LABEL_MAPPING[label],
            review_date=review_date,
        )
        if text_norm in PLACEHOLDERS:
            row.drop_stage = "placeholder"
            row.drop_reason = "normalized text is a listed placeholder"
            row.final_status = "dropped_before_canonical"
        rows.append(row)

    if not rows:
        raise PreprocessingError("Input CSV contains no data rows")

    info = InputInfo(
        display_path=manifest_relative_path(input_path, PROJECT_ROOT),
        size_bytes=len(raw_bytes),
        sha256=actual_sha256,
    )
    return rows, info


def new_exact_conflict_stats() -> dict[str, Any]:
    return {
        "groups_total": 0,
        "rows_total": 0,
        "cross_period_groups": 0,
        "groups_with_validation_or_test_member": 0,
        "label_set_counts": Counter(),
        "period_combination_counts": Counter(),
    }


def new_mixed_cluster_stats() -> dict[str, Any]:
    return {
        "clusters_total": 0,
        "rows_total": 0,
        "cross_period_clusters": 0,
        "clusters_with_validation_or_test_member": 0,
        "anchor_period_counts": Counter(),
        "label_set_counts": Counter(),
        "period_combination_counts": Counter(),
    }


def ordered_periods(periods: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted(set(periods), key=lambda item: PERIOD_ORDER[item]))


def finalize_counter_mapping(stats: Mapping[str, Any]) -> dict[str, Any]:
    finalized: dict[str, Any] = {}
    for key, value in stats.items():
        if isinstance(value, Counter):
            finalized[key] = {str(k): int(v) for k, v in sorted(value.items())}
        else:
            finalized[key] = value
    return finalized


def build_exact_groups(rows: list[RowRecord]) -> list[ExactGroup]:
    """Group non-placeholder rows by normalized text; fail on truncated-ID collision."""
    groups_by_id: dict[str, ExactGroup] = {}
    for row_index, row in enumerate(rows):
        if row.drop_stage == "placeholder":
            continue
        group_id = make_exact_group_id(row.text_norm)
        existing = groups_by_id.get(group_id)
        if existing is None:
            existing = ExactGroup(group_id=group_id, text_norm=row.text_norm)
            groups_by_id[group_id] = existing
        elif existing.text_norm != row.text_norm:
            raise IdCollisionError(
                "exact_group_id collision: same ID maps to different normalized text "
                f"({group_id})"
            )
        row.exact_group_id = group_id
        existing.row_indices.append(row_index)
    return list(groups_by_id.values())


def process_exact_groups(
    rows: list[RowRecord], groups: list[ExactGroup]
) -> tuple[list[ExactGroup], dict[str, Any]]:
    """Apply exact label-conflict removal, <2-token filtering, and representative choice."""
    conflict_stats = new_exact_conflict_stats()
    eligible: list[ExactGroup] = []

    for group in groups:
        group_rows = [rows[index] for index in group.row_indices]
        labels = tuple(sorted({row.label for row in group_rows}))
        group.labels = labels
        min_date = min(row.review_date for row in group_rows)
        max_date = max(row.review_date for row in group_rows)
        group.min_date = min_date
        group.max_date = max_date

        for row in group_rows:
            row.exact_group_size = len(group_rows)
            row.exact_group_min_date = min_date
            row.exact_group_max_date = max_date

        # Conflict is evaluated globally on sentiment labels, across all periods.
        if len(labels) > 1:
            periods = ordered_periods(
                period_for_timestamp(row.review_date) for row in group_rows
            )
            period_combo = "|".join(periods)
            label_combo = "|".join(labels)
            conflict_stats["groups_total"] += 1
            conflict_stats["rows_total"] += len(group_rows)
            if len(periods) > 1:
                conflict_stats["cross_period_groups"] += 1
            if any(p in {"validation", "test"} for p in periods):
                conflict_stats["groups_with_validation_or_test_member"] += 1
            conflict_stats["label_set_counts"][label_combo] += 1
            conflict_stats["period_combination_counts"][period_combo] += 1
            reason = f"labels={label_combo}; periods={period_combo}"
            for row in group_rows:
                row.drop_stage = "exact_label_conflict"
                row.drop_reason = reason
                row.final_status = "dropped_before_canonical"
            continue

        group.label = labels[0]
        if len(group.text_norm.split()) < MIN_TOKENS:
            for row in group_rows:
                row.drop_stage = "lt_2_tokens"
                row.drop_reason = f"token_count={len(group.text_norm.split())}"
                row.final_status = "dropped_before_canonical"
            continue

        # Deterministic exact-group representative: earliest date, then source_row.
        canonical_index = min(
            group.row_indices,
            key=lambda idx: (rows[idx].review_date, rows[idx].source_row),
        )
        canonical = rows[canonical_index]
        group.canonical_index = canonical_index
        group.canonical_review_id = canonical.review_id
        for index in group.row_indices:
            row = rows[index]
            row.exact_group_kept_review_id = canonical.review_id
            if index != canonical_index:
                row.drop_stage = "exact_duplicate"
                row.drop_reason = f"exact duplicate of {canonical.review_id}"
        eligible.append(group)

    return eligible, conflict_stats


def build_shingles(text_norm: str) -> frozenset[str]:
    compact = text_norm.replace(" ", "")
    if not compact:
        raise PreprocessingError("Cannot shingle empty normalized text")
    if len(compact) <= SHINGLE_SIZE:
        return frozenset((compact,))
    return frozenset(
        compact[i : i + SHINGLE_SIZE]
        for i in range(len(compact) - SHINGLE_SIZE + 1)
    )


_SINGLE_SHINGLE_CACHE: dict[str, frozenset[str]] = {}


def cached_shingles(text_norm: str) -> frozenset[str]:
    """Small deterministic cache used only during candidate verification."""
    cached = _SINGLE_SHINGLE_CACHE.get(text_norm)
    if cached is None:
        cached = build_shingles(text_norm)
        if len(_SINGLE_SHINGLE_CACHE) >= 4096:
            _SINGLE_SHINGLE_CACHE.clear()
        _SINGLE_SHINGLE_CACHE[text_norm] = cached
    return cached


def hash_shingle(shingle: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(
            shingle.encode("utf-8"),
            digest_size=8,
            person=MINHASH_PERSON,
        ).digest(),
        "big",
    )


def derive_minhash_coefficients() -> tuple[tuple[int, int], ...]:
    coefficients: list[tuple[int, int]] = []
    for index in range(MINHASH_COUNT):
        a_bytes = hashlib.sha256(
            f"{MINHASH_SEED}|A|{index}".encode("utf-8")
        ).digest()[:8]
        b_bytes = hashlib.sha256(
            f"{MINHASH_SEED}|B|{index}".encode("utf-8")
        ).digest()[:8]
        a_value = 1 + int.from_bytes(a_bytes, "big") % (MINHASH_PRIME - 1)
        b_value = int.from_bytes(b_bytes, "big") % MINHASH_PRIME
        coefficients.append((a_value, b_value))
    return tuple(coefficients)


def minhash_signature(
    text_norm: str, coefficients: tuple[tuple[int, int], ...]
) -> tuple[int, ...]:
    shingles = cached_shingles(text_norm)
    base_hashes = [hash_shingle(shingle) for shingle in sorted(shingles)]
    return tuple(
        min((a_value * x + b_value) % MINHASH_PRIME for x in base_hashes)
        for a_value, b_value in coefficients
    )


def build_lsh_candidate_pairs(
    signatures: Mapping[str, tuple[int, ...]]
) -> set[tuple[str, str]]:
    if LSH_BANDS * LSH_ROWS_PER_BAND != MINHASH_COUNT:
        raise PreprocessingError("Invalid LSH band/row configuration")
    buckets: dict[tuple[int, tuple[int, ...]], list[str]] = defaultdict(list)
    for review_id in sorted(signatures):
        signature = signatures[review_id]
        if len(signature) != MINHASH_COUNT:
            raise PreprocessingError("MinHash signature length mismatch")
        for band_index in range(LSH_BANDS):
            start = band_index * LSH_ROWS_PER_BAND
            band = signature[start : start + LSH_ROWS_PER_BAND]
            buckets[(band_index, band)].append(review_id)

    pairs: set[tuple[str, str]] = set()
    for bucket_key in sorted(buckets):
        members = buckets[bucket_key]
        for left, right in combinations(members, 2):
            pairs.add((left, right) if left < right else (right, left))
    return pairs


def jaccard_passes(left: frozenset[str], right: frozenset[str]) -> bool:
    """Exact integer Jaccard >= 0.85 (17/20), avoiding floating point."""
    intersection = len(left & right)
    union = len(left) + len(right) - intersection
    return (
        union > 0
        and JACCARD_THRESHOLD_DENOMINATOR * intersection
        >= JACCARD_THRESHOLD_NUMERATOR * union
    )


class UnionFind:
    """Deterministic union-find; root tie-break uses lexicographic item order."""

    __slots__ = ("parent", "sizes")

    def __init__(self, items: Iterable[str]) -> None:
        ordered = sorted(items)
        self.parent = {item: item for item in ordered}
        self.sizes = {item: 1 for item in ordered}

    def find(self, item: str) -> str:
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != item:
            parent = self.parent[item]
            self.parent[item] = root
            item = parent
        return root

    def union(self, left: str, right: str) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return
        if self.sizes[root_left] < self.sizes[root_right] or (
            self.sizes[root_left] == self.sizes[root_right]
            and root_left > root_right
        ):
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        self.sizes[root_left] += self.sizes[root_right]


def resolve_clusters(
    eligible_groups: list[ExactGroup],
) -> tuple[list[ClusterRecord], dict[str, int]]:
    """Run deterministic MinHash-LSH, exact Jaccard verification, and clustering."""
    coefficients = derive_minhash_coefficients()
    groups_by_review_id = {
        group.canonical_review_id: group for group in eligible_groups
    }
    if any(review_id is None for review_id in groups_by_review_id):
        raise PreprocessingError("Eligible exact group lacks a representative")

    signatures: dict[str, tuple[int, ...]] = {}
    for review_id in sorted(groups_by_review_id):
        assert review_id is not None
        signatures[review_id] = minhash_signature(
            groups_by_review_id[review_id].text_norm, coefficients
        )

    candidate_pairs = build_lsh_candidate_pairs(signatures)
    union_find = UnionFind(signatures)
    verified_edges = 0
    for left_id, right_id in sorted(candidate_pairs):
        left_group = groups_by_review_id[left_id]
        right_group = groups_by_review_id[right_id]
        if jaccard_passes(
            cached_shingles(left_group.text_norm),
            cached_shingles(right_group.text_norm),
        ):
            verified_edges += 1
            union_find.union(left_id, right_id)

    components: dict[str, list[str]] = defaultdict(list)
    for review_id in sorted(signatures):
        components[union_find.find(review_id)].append(review_id)
    member_lists = sorted(tuple(members) for members in components.values())

    clusters: list[ClusterRecord] = []
    cluster_id_map: dict[str, tuple[str, ...]] = {}
    for member_ids in member_lists:
        cluster_id = make_cluster_id(member_ids)
        existing_members = cluster_id_map.get(cluster_id)
        if existing_members is not None and existing_members != member_ids:
            raise IdCollisionError(
                "cluster_id collision: same ID maps to different member sets "
                f"({cluster_id})"
            )
        cluster_id_map[cluster_id] = member_ids

        member_groups = [groups_by_review_id[rid] for rid in member_ids]
        if any(
            group.label is None
            or group.min_date is None
            or group.max_date is None
            or group.canonical_review_id is None
            for group in member_groups
        ):
            raise PreprocessingError("Incomplete eligible group reached clustering")

        labels = tuple(sorted({group.label for group in member_groups if group.label is not None}))
        if not labels:
            raise PreprocessingError("Cluster has no label")
        min_review_date = min(
            group.min_date for group in member_groups if group.min_date is not None
        )
        max_review_date = max(
            group.max_date for group in member_groups if group.max_date is not None
        )
        raw_row_count = sum(group.size for group in member_groups)
        is_mixed = len(labels) > 1
        decision = "dropped_mixed" if is_mixed else "kept_single"
        kept_review_id: str | None = None
        split: str | None = None
        if not is_mixed:
            representative_group = min(
                member_groups,
                key=lambda group: (group.min_date, group.canonical_review_id),
            )
            kept_review_id = representative_group.canonical_review_id
            split = split_for_anchor(max_review_date)

        clusters.append(
            ClusterRecord(
                cluster_id=cluster_id,
                member_group_ids=tuple(group.group_id for group in member_groups),
                member_review_ids=member_ids,
                cluster_size=len(member_groups),
                raw_row_count=raw_row_count,
                label_set=labels,
                is_mixed=is_mixed,
                min_review_date=min_review_date,
                max_review_date=max_review_date,
                cluster_anchor_date=max_review_date,
                decision=decision,
                kept_review_id=kept_review_id,
                split=split,
            )
        )

    lsh_stats = {
        "candidate_pairs": len(candidate_pairs),
        "verified_edges": verified_edges,
    }
    return clusters, lsh_stats


def apply_cluster_outcomes(
    rows: list[RowRecord],
    clusters: list[ClusterRecord],
    groups_by_id: Mapping[str, ExactGroup],
) -> dict[str, Any]:
    """Propagate cluster metadata to every raw row, including exact duplicates."""
    mixed_stats = new_mixed_cluster_stats()

    def assign_metadata(row: RowRecord, cluster: ClusterRecord) -> None:
        row.cluster_id = cluster.cluster_id
        row.cluster_size = cluster.cluster_size
        row.raw_row_count = cluster.raw_row_count
        row.min_review_date = cluster.min_review_date
        row.max_review_date = cluster.max_review_date
        row.cluster_anchor_date = cluster.cluster_anchor_date
        row.cluster_decision = cluster.decision
        row.cluster_final_review_id = cluster.kept_review_id
        row.final_kept_review_id = cluster.kept_review_id
        row.split = cluster.split

    for cluster in clusters:
        member_groups = [groups_by_id[gid] for gid in cluster.member_group_ids]
        if cluster.is_mixed:
            all_indices = [
                index for group in member_groups for index in group.row_indices
            ]
            periods = ordered_periods(
                period_for_timestamp(rows[index].review_date) for index in all_indices
            )
            period_combo = "|".join(periods)
            label_combo = "|".join(cluster.label_set)
            mixed_stats["clusters_total"] += 1
            mixed_stats["rows_total"] += cluster.raw_row_count
            if len(periods) > 1:
                mixed_stats["cross_period_clusters"] += 1
            if any(p in {"validation", "test"} for p in periods):
                mixed_stats["clusters_with_validation_or_test_member"] += 1
            mixed_stats["anchor_period_counts"][
                period_for_timestamp(cluster.cluster_anchor_date)
            ] += 1
            mixed_stats["label_set_counts"][label_combo] += 1
            mixed_stats["period_combination_counts"][period_combo] += 1

        reason = (
            f"labels={'|'.join(cluster.label_set)}; periods="
            f"{'|'.join(ordered_periods(period_for_timestamp(rows[i].review_date) for g in member_groups for i in g.row_indices))}"
        )
        for group in member_groups:
            for index in group.row_indices:
                row = rows[index]
                assign_metadata(row, cluster)
                is_canonical = index == group.canonical_index
                if cluster.is_mixed:
                    if is_canonical:
                        row.drop_stage = "near_dup_label_conflict"
                        row.drop_reason = reason
                    row.final_status = "excluded_with_mixed_cluster"
                    row.final_kept_review_id = None
                elif is_canonical:
                    if group.canonical_review_id == cluster.kept_review_id:
                        row.drop_stage = None
                        row.drop_reason = None
                        row.final_status = "selected"
                    else:
                        row.drop_stage = "near_dup_redundant"
                        row.drop_reason = (
                            f"near-duplicate representative collapsed to "
                            f"{cluster.kept_review_id}"
                        )
                        row.final_status = "collapsed_to_final_representative"
                else:
                    # Exact duplicates retain drop_stage=exact_duplicate but inherit
                    # the final cluster outcome and final representative.
                    row.final_status = "collapsed_to_final_representative"

    return mixed_stats


def validate_pipeline(
    rows: list[RowRecord],
    groups: list[ExactGroup],
    eligible_groups: list[ExactGroup],
    clusters: list[ClusterRecord],
    raw_row_count: int,
) -> None:
    """Fail closed if lineage, cluster, date, label, or split invariants do not hold."""
    if set(SPLIT_FIELDS) & FORBIDDEN_SPLIT_FIELDS:
        raise ValidationError("Forbidden field present in split output schema")
    if len(rows) != raw_row_count:
        raise ValidationError("Lineage row count differs from raw row count")

    allowed_final_statuses = (
        "selected",
        "collapsed_to_final_representative",
        "excluded_with_mixed_cluster",
        "dropped_before_canonical",
    )
    final_status_counts = Counter(row.final_status for row in rows)
    unexpected_final_statuses = sorted(
        (
            status
            for status in final_status_counts
            if status not in allowed_final_statuses
        ),
        key=str,
    )
    if unexpected_final_statuses:
        raise ValidationError(
            f"Invalid final_status values: {unexpected_final_statuses!r}"
        )
    total_with_final_status = sum(
        int(final_status_counts.get(status, 0))
        for status in allowed_final_statuses
    )
    if total_with_final_status != raw_row_count:
        raise ValidationError("Final-status partition count differs from raw row count")

    pre_lsh_cluster_fields = (
        "cluster_id",
        "cluster_size",
        "raw_row_count",
        "min_review_date",
        "max_review_date",
        "cluster_anchor_date",
        "cluster_decision",
        "cluster_final_review_id",
        "final_kept_review_id",
        "split",
    )
    placeholder_exact_fields = (
        "exact_group_id",
        "exact_group_size",
        "exact_group_min_date",
        "exact_group_max_date",
        "exact_group_kept_review_id",
    )

    def require_none_fields(
        row: RowRecord, field_names: tuple[str, ...], context: str
    ) -> None:
        for field_name in field_names:
            if getattr(row, field_name) is not None:
                raise ValidationError(
                    f"{context} row {row.review_id} has non-None {field_name}"
                )

    rows_by_id: dict[str, RowRecord] = {}
    for expected_source_row, row in enumerate(rows, start=1):
        if row.source_row != expected_source_row:
            raise ValidationError("source_row is not contiguous and 1-based")
        expected_review_id = f"sp_{expected_source_row:06d}"
        if row.review_id != expected_review_id:
            raise ValidationError(f"Unexpected review_id at row {expected_source_row}")
        if row.review_id in rows_by_id:
            raise ValidationError("Duplicate review_id in lineage")
        rows_by_id[row.review_id] = row
        if row.rating not in RATING_TO_LABEL:
            raise ValidationError("Rating outside approved range")
        if row.label != RATING_TO_LABEL[row.rating]:
            raise ValidationError("Label does not match rating mapping")
        if row.label_id != LABEL_MAPPING[row.label]:
            raise ValidationError("label_id does not match label mapping")
        if row.text_norm != normalize_text(row.text):
            raise ValidationError(f"text_norm mismatch at row {row.review_id}")
        is_placeholder = row.text_norm in PLACEHOLDERS
        if is_placeholder:
            if (
                row.drop_stage != "placeholder"
                or row.final_status != "dropped_before_canonical"
            ):
                raise ValidationError(
                    f"Placeholder status mismatch at row {row.review_id}"
                )
            require_none_fields(
                row,
                placeholder_exact_fields + pre_lsh_cluster_fields,
                "Placeholder",
            )
        else:
            if row.drop_stage == "placeholder":
                raise ValidationError(
                    f"Non-placeholder row marked as placeholder: {row.review_id}"
                )
            if row.exact_group_id != make_exact_group_id(row.text_norm):
                raise ValidationError(
                    f"exact_group_id mismatch at row {row.review_id}"
                )

    groups_by_id: dict[str, ExactGroup] = {}
    groups_by_canonical_id: dict[str, ExactGroup] = {}
    canonical_ids_seen: set[str] = set()
    placeholder_count = 0
    for row in rows:
        if row.final_status == "dropped_before_canonical" and row.drop_stage == "placeholder":
            placeholder_count += 1

    for group in groups:
        if group.group_id in groups_by_id:
            raise ValidationError("Duplicate exact_group_id in group table")
        groups_by_id[group.group_id] = group
        if group.min_date is None or group.max_date is None:
            raise ValidationError("Exact group lacks min/max date")
        if group.min_date > group.max_date:
            raise ValidationError("Exact group min date exceeds max date")
        if not group.row_indices:
            raise ValidationError("Exact group has no rows")
        member_dates = [rows[index].review_date for index in group.row_indices]
        if group.min_date != min(member_dates) or group.max_date != max(member_dates):
            raise ValidationError("Exact-group min/max date mismatch")
        for index in group.row_indices:
            row = rows[index]
            if row.exact_group_id != group.group_id:
                raise ValidationError("Row exact_group_id does not match group membership")
            if row.text_norm != group.text_norm:
                raise ValidationError("Exact group contains differing normalized text")
            if row.exact_group_size != group.size:
                raise ValidationError("exact_group_size mismatch")
            if row.exact_group_min_date != group.min_date:
                raise ValidationError("exact_group_min_date mismatch")
            if row.exact_group_max_date != group.max_date:
                raise ValidationError("exact_group_max_date mismatch")
        if len(group.labels) > 1:
            if group.canonical_index is not None or group.canonical_review_id is not None:
                raise ValidationError("Conflict exact group unexpectedly has a canonical row")
            for index in group.row_indices:
                row = rows[index]
                if row.exact_group_kept_review_id is not None:
                    raise ValidationError("Conflict exact group has a kept representative")
                if row.final_status != "dropped_before_canonical":
                    raise ValidationError("Conflict exact group row has wrong status")
                if row.drop_stage != "exact_label_conflict":
                    raise ValidationError("Conflict exact group row has wrong drop stage")
                require_none_fields(
                    row, pre_lsh_cluster_fields, "Exact-conflict"
                )
        elif group.canonical_index is None:
            for index in group.row_indices:
                row = rows[index]
                if row.drop_stage != "lt_2_tokens":
                    raise ValidationError("Short exact group row has wrong drop stage")
                if row.final_status != "dropped_before_canonical":
                    raise ValidationError("Short exact group row has wrong final status")
                if row.exact_group_kept_review_id is not None:
                    raise ValidationError("Short exact group has a kept representative")
                require_none_fields(
                    row, pre_lsh_cluster_fields, "Short-token"
                )
        else:
            expected_index = min(
                group.row_indices,
                key=lambda i: (rows[i].review_date, rows[i].source_row),
            )
            if group.canonical_index != expected_index:
                raise ValidationError("Exact-group representative tie-break mismatch")
            canonical = rows[group.canonical_index]
            if group.canonical_review_id != canonical.review_id:
                raise ValidationError("Canonical review_id mismatch")
            assert group.canonical_review_id is not None
            if group.canonical_review_id in groups_by_canonical_id:
                raise ValidationError("Canonical representative reused by multiple groups")
            groups_by_canonical_id[group.canonical_review_id] = group
            if group.label not in group.labels:
                raise ValidationError("Eligible exact-group label is inconsistent")
            if group.canonical_review_id in canonical_ids_seen:
                raise ValidationError("Canonical representative reused by multiple groups")
            canonical_ids_seen.add(group.canonical_review_id)
            for index in group.row_indices:
                row = rows[index]
                if row.exact_group_kept_review_id != group.canonical_review_id:
                    raise ValidationError("exact_group_kept_review_id mismatch")
                if index == group.canonical_index:
                    if row.drop_stage not in {
                        None,
                        "near_dup_redundant",
                        "near_dup_label_conflict",
                    }:
                        raise ValidationError("Canonical row has an invalid elimination stage")
                elif row.drop_stage != "exact_duplicate":
                    raise ValidationError("Exact duplicate row has wrong drop stage")

    if len(canonical_ids_seen) != len(eligible_groups):
        raise ValidationError("Eligible group count mismatch")

    for row in rows:
        if row.final_status == "dropped_before_canonical":
            if row.drop_stage not in {"placeholder", "exact_label_conflict", "lt_2_tokens"}:
                raise ValidationError("dropped_before_canonical has invalid drop stage")
            if row.final_kept_review_id is not None or row.split is not None:
                raise ValidationError("dropped_before_canonical has final reference/split")
            if row.exact_group_kept_review_id is not None:
                raise ValidationError("dropped_before_canonical has exact representative")
        elif row.cluster_id is None:
            raise ValidationError("Post-LSH row lacks cluster_id")

    clusters_by_id: dict[str, ClusterRecord] = {}
    covered_canonical_ids: set[str] = set()
    for cluster in clusters:
        if cluster.cluster_id in clusters_by_id:
            raise ValidationError("Duplicate cluster_id")
        clusters_by_id[cluster.cluster_id] = cluster
        if len(cluster.member_group_ids) != cluster.cluster_size:
            raise ValidationError("cluster_size differs from member exact-group count")
        if len(cluster.member_review_ids) != cluster.cluster_size:
            raise ValidationError("member_review_ids length mismatch")
        if cluster.member_review_ids != tuple(sorted(cluster.member_review_ids)):
            raise ValidationError("Cluster member review IDs are not sorted")
        if make_cluster_id(cluster.member_review_ids) != cluster.cluster_id:
            raise ValidationError("cluster_id does not match approved hash formula")
        total_raw = 0
        labels: set[str] = set()
        group_min_dates: list[datetime] = []
        group_max_dates: list[datetime] = []
        for group_id in cluster.member_group_ids:
            group = groups_by_id.get(group_id)
            if group is None or group.canonical_index is None:
                raise ValidationError("Cluster references non-eligible exact group")
            if group.canonical_review_id in covered_canonical_ids:
                raise ValidationError("Eligible exact group belongs to multiple clusters")
            assert group.canonical_review_id is not None
            covered_canonical_ids.add(group.canonical_review_id)
            total_raw += group.size
            if group.label is not None:
                labels.add(group.label)
            assert group.min_date is not None and group.max_date is not None
            group_min_dates.append(group.min_date)
            group_max_dates.append(group.max_date)
        if tuple(group.group_id for group in (groups_by_id[gid] for gid in cluster.member_group_ids)) != cluster.member_group_ids:
            raise ValidationError("member_group_ids ordering mismatch")
        if total_raw != cluster.raw_row_count:
            raise ValidationError("raw_row_count mismatch")
        if tuple(sorted(labels)) != cluster.label_set:
            raise ValidationError("Cluster label_set mismatch")
        if cluster.min_review_date != min(group_min_dates):
            raise ValidationError("Cluster min_review_date mismatch")
        if cluster.max_review_date != max(group_max_dates):
            raise ValidationError("Cluster max_review_date mismatch")
        if cluster.cluster_anchor_date != cluster.max_review_date:
            raise ValidationError("cluster_anchor_date must equal max_review_date")
        if cluster.min_review_date > cluster.max_review_date:
            raise ValidationError("Cluster min date exceeds max date")
        if cluster.is_mixed != (len(cluster.label_set) > 1):
            raise ValidationError("is_mixed flag mismatch")
        if cluster.is_mixed:
            if cluster.decision != "dropped_mixed":
                raise ValidationError("Mixed cluster decision mismatch")
            if cluster.kept_review_id is not None or cluster.split is not None:
                raise ValidationError("Mixed cluster must have no representative or split")
        else:
            if cluster.decision != "kept_single" or cluster.kept_review_id is None:
                raise ValidationError("Pure cluster lacks representative/decision")
            if cluster.split != split_for_anchor(cluster.cluster_anchor_date):
                raise ValidationError("Cluster split disagrees with max_review_date rule")
            if cluster.kept_review_id not in rows_by_id:
                raise ValidationError("Cluster representative is missing from lineage")
        # Exact ordered member IDs must correspond one-to-one with member groups.
        ordered_group_ids = tuple(
            groups_by_canonical_id[rid].group_id
            for rid in cluster.member_review_ids
        )
        if ordered_group_ids != cluster.member_group_ids:
            raise ValidationError("Cluster group IDs do not align with member review IDs")

    if covered_canonical_ids != canonical_ids_seen:
        raise ValidationError("Clusters do not cover every eligible exact group exactly once")
    if len(clusters) != len(clusters_by_id):
        raise ValidationError("Cluster count mismatch")

    selected_by_cluster: dict[str, list[str]] = defaultdict(list)
    cluster_splits_from_rows: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row.cluster_id is None:
            continue
        cluster = clusters_by_id.get(row.cluster_id)
        if cluster is None:
            raise ValidationError("Lineage row references unknown cluster_id")
        if row.cluster_size != cluster.cluster_size:
            raise ValidationError("Inherited cluster_size mismatch")
        if row.raw_row_count != cluster.raw_row_count:
            raise ValidationError("Inherited raw_row_count mismatch")
        if row.min_review_date != cluster.min_review_date:
            raise ValidationError("Inherited min_review_date mismatch")
        if row.max_review_date != cluster.max_review_date:
            raise ValidationError("Inherited max_review_date mismatch")
        if row.cluster_anchor_date != cluster.cluster_anchor_date:
            raise ValidationError("Inherited cluster_anchor_date mismatch")
        if row.cluster_decision != cluster.decision:
            raise ValidationError("Inherited cluster_decision mismatch")
        if row.cluster_final_review_id != cluster.kept_review_id:
            raise ValidationError("Inherited cluster_final_review_id mismatch")
        if row.final_kept_review_id != cluster.kept_review_id:
            raise ValidationError("Inherited final_kept_review_id mismatch")
        if row.split != cluster.split:
            raise ValidationError("Inherited split mismatch")
        if row.cluster_anchor_date != row.max_review_date:
            raise ValidationError("Row anchor/max date mismatch")
        if row.cluster_anchor_date is None or row.cluster_anchor_date != cluster.max_review_date:
            raise ValidationError("Missing inherited cluster anchor")
        if row.final_status == "selected":
            if cluster.is_mixed or row.review_id != cluster.kept_review_id:
                raise ValidationError("Selected row does not equal kept cluster representative")
            selected_by_cluster[cluster.cluster_id].append(row.review_id)
        if row.split is not None:
            if row.split != split_for_anchor(row.cluster_anchor_date):
                raise ValidationError("Row split disagrees with cluster anchor date")
            cluster_splits_from_rows[row.cluster_id].add(row.split)

    for cluster in clusters:
        selected_ids = selected_by_cluster.get(cluster.cluster_id, [])
        if cluster.is_mixed:
            if selected_ids:
                raise ValidationError("Mixed cluster contains selected rows")
        elif selected_ids != [cluster.kept_review_id]:
            raise ValidationError("Pure cluster must have exactly one selected representative")
        if len(cluster_splits_from_rows.get(cluster.cluster_id, set())) > 1:
            raise ValidationError("A cluster appears in more than one split")

    selected_ids = {row.review_id for row in rows if row.final_status == "selected"}
    if len(selected_ids) != sum(1 for cluster in clusters if not cluster.is_mixed):
        raise ValidationError("Selected row count differs from kept cluster count")
    for row in rows:
        if row.final_status == "selected":
            if row.drop_stage is not None or row.split not in SPLIT_NAMES:
                raise ValidationError("Selected row has drop stage or invalid split")
            if row.final_kept_review_id != row.review_id:
                raise ValidationError("Selected row must reference itself")
        elif row.final_status == "collapsed_to_final_representative":
            if row.final_kept_review_id is not None and row.final_kept_review_id not in selected_ids:
                raise ValidationError("final_kept_review_id is dangling")
            if row.split not in SPLIT_NAMES:
                raise ValidationError("Collapsed row lacks valid split")
            if row.final_kept_review_id not in selected_ids:
                raise ValidationError("Collapsed row lacks final selected representative")
            if row.cluster_id is not None:
                cluster = clusters_by_id[row.cluster_id]
                if cluster.is_mixed or cluster.kept_review_id != row.final_kept_review_id:
                    raise ValidationError("Collapsed row final representative mismatch")
        elif row.final_status == "excluded_with_mixed_cluster":
            if row.final_kept_review_id is not None or row.split is not None:
                raise ValidationError("Mixed-cluster row has final reference/split")
            if row.cluster_id is None or not clusters_by_id[row.cluster_id].is_mixed:
                raise ValidationError("Excluded row is not in a mixed cluster")
        if row.final_status != "excluded_with_mixed_cluster" and row.cluster_id is not None and row.split is None:
            raise ValidationError("Kept-cluster row lacks split")

    if placeholder_count + sum(group.size for group in groups) != len(rows):
        raise ValidationError("Lineage does not cover every raw row exactly once")


def label_distribution(items: Iterable[RowRecord]) -> dict[str, int]:
    counts = Counter(row.label for row in items)
    return {label: int(counts.get(label, 0)) for label in LABEL_MAPPING}


def finalized_conflict_stats(stats: Mapping[str, Any]) -> dict[str, Any]:
    return finalize_counter_mapping(stats)


def lineage_record(row: RowRecord) -> dict[str, Any]:
    return {
        "review_id": row.review_id,
        "source_row": row.source_row,
        "text": row.text,
        "text_norm": row.text_norm,
        "rating": row.rating,
        "label": row.label,
        "label_id": row.label_id,
        "review_date": format_timestamp(row.review_date),
        "exact_group_id": row.exact_group_id,
        "exact_group_size": row.exact_group_size,
        "exact_group_min_date": format_timestamp(row.exact_group_min_date),
        "exact_group_max_date": format_timestamp(row.exact_group_max_date),
        "exact_group_kept_review_id": row.exact_group_kept_review_id,
        "drop_stage": row.drop_stage,
        "drop_reason": row.drop_reason,
        "cluster_id": row.cluster_id,
        "cluster_size": row.cluster_size,
        "raw_row_count": row.raw_row_count,
        "min_review_date": format_timestamp(row.min_review_date),
        "max_review_date": format_timestamp(row.max_review_date),
        "cluster_anchor_date": format_timestamp(row.cluster_anchor_date),
        "cluster_decision": row.cluster_decision,
        "cluster_final_review_id": row.cluster_final_review_id,
        "final_status": row.final_status,
        "final_kept_review_id": row.final_kept_review_id,
        "split": row.split,
    }


def cluster_record_row(cluster: ClusterRecord) -> dict[str, Any]:
    return {
        "cluster_id": cluster.cluster_id,
        "member_group_ids": "|".join(cluster.member_group_ids),
        "member_review_ids": "|".join(cluster.member_review_ids),
        "cluster_size": cluster.cluster_size,
        "raw_row_count": cluster.raw_row_count,
        "label_set": "|".join(cluster.label_set),
        "is_mixed": "true" if cluster.is_mixed else "false",
        "min_review_date": format_timestamp(cluster.min_review_date),
        "max_review_date": format_timestamp(cluster.max_review_date),
        "cluster_anchor_date": format_timestamp(cluster.cluster_anchor_date),
        "decision": cluster.decision,
        "kept_review_id": cluster.kept_review_id,
        "split": cluster.split,
    }


def split_record(row: RowRecord) -> dict[str, Any]:
    return {
        "review_id": row.review_id,
        "text": row.text,
        "label": row.label,
        "label_id": row.label_id,
        "cluster_id": row.cluster_id,
    }


def write_csv_rows(
    path: Path,
    fieldnames: tuple[str, ...],
    records: Iterable[Mapping[str, Any]],
) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(
            handle,
            quoting=csv.QUOTE_ALL,
            lineterminator="\n",
        )
        writer.writerow(fieldnames)
        for record in records:
            writer.writerow(
                ["" if record.get(name) is None else record.get(name) for name in fieldnames]
            )
            count += 1
    return count


def write_json_file(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def output_info(path: Path, rows: int | None = None) -> dict[str, Any]:
    info: dict[str, Any] = {
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    if rows is not None:
        info["rows"] = rows
    return info


def date_min_max(values: Iterable[datetime]) -> tuple[str | None, str | None]:
    collected = list(values)
    if not collected:
        return None, None
    return format_timestamp(min(collected)), format_timestamp(max(collected))


def build_split_summary(
    split_name: str,
    rows: list[RowRecord],
    selected_rows: list[RowRecord],
    clusters: list[ClusterRecord],
) -> dict[str, Any]:
    split_clusters = [cluster for cluster in clusters if cluster.split == split_name]
    split_selected = [row for row in selected_rows if row.split == split_name]
    split_lineage = [row for row in rows if row.split == split_name]
    anchor_min, anchor_max = date_min_max(
        cluster.cluster_anchor_date for cluster in split_clusters
    )
    selected_min, selected_max = date_min_max(row.review_date for row in split_selected)
    lineage_min, lineage_max = date_min_max(row.review_date for row in split_lineage)
    label_counts = label_distribution(split_selected)
    return {
        "clusters": len(split_clusters),
        "selected_rows": len(split_selected),
        "selected_label_counts": label_counts,
        "selected_label_id_counts": {
            str(LABEL_MAPPING[label]): count for label, count in label_counts.items()
        },
        "cluster_anchor_min": anchor_min,
        "cluster_anchor_max": anchor_max,
        "selected_review_date_min": selected_min,
        "selected_review_date_max": selected_max,
        "lineage_rows_inheriting_split": len(split_lineage),
        "lineage_raw_review_date_min": lineage_min,
        "lineage_raw_review_date_max": lineage_max,
    }


def build_manifest_base(
    rows: list[RowRecord],
    groups: list[ExactGroup],
    eligible_groups: list[ExactGroup],
    clusters: list[ClusterRecord],
    input_info: InputInfo,
    exact_conflict_stats: Mapping[str, Any],
    mixed_cluster_stats: Mapping[str, Any],
    lsh_stats: Mapping[str, int],
) -> dict[str, Any]:
    stage_counts = Counter(
        row.drop_stage if row.drop_stage is not None else "selected" for row in rows
    )
    final_status_counts = Counter(row.final_status for row in rows)
    raw_rows = len(rows)
    selected_rows_list = [row for row in rows if row.final_status == "selected"]
    exact_conflict_groups = sum(1 for group in groups if len(group.labels) > 1)
    lt_2_tokens_groups = sum(
        1 for group in groups if len(group.labels) == 1 and group.canonical_index is None
    )
    pure_clusters = sum(1 for cluster in clusters if not cluster.is_mixed)
    mixed_clusters = sum(1 for cluster in clusters if cluster.is_mixed)
    mixed_rows_total = sum(
        cluster.raw_row_count for cluster in clusters if cluster.is_mixed
    )
    counts = {
        "raw_rows": raw_rows,
        "placeholder_rows": int(stage_counts.get("placeholder", 0)),
        "non_placeholder_rows": raw_rows - int(stage_counts.get("placeholder", 0)),
        "exact_conflict_groups": exact_conflict_groups,
        "exact_conflict_rows": int(stage_counts.get("exact_label_conflict", 0)),
        "lt_2_tokens_groups": lt_2_tokens_groups,
        "lt_2_tokens_rows": int(stage_counts.get("lt_2_tokens", 0)),
        "eligible_exact_groups_before_lsh": len(eligible_groups),
        "exact_duplicate_rows": int(stage_counts.get("exact_duplicate", 0)),
        "lsh_canonical_input_groups": len(eligible_groups),
        "lsh_candidate_pairs": int(lsh_stats["candidate_pairs"]),
        "lsh_verified_edges": int(lsh_stats["verified_edges"]),
        "near_duplicate_clusters_total": len(clusters),
        "near_duplicate_pure_clusters": pure_clusters,
        "near_duplicate_mixed_clusters": mixed_clusters,
        "near_duplicate_mixed_cluster_rows_total": mixed_rows_total,
        "near_duplicate_label_conflict_representative_rows": int(
            stage_counts.get("near_dup_label_conflict", 0)
        ),
        "near_duplicate_redundant_representative_rows": int(
            stage_counts.get("near_dup_redundant", 0)
        ),
        "selected_rows": len(selected_rows_list),
        "dropped_rows": raw_rows - len(selected_rows_list),
        "by_drop_stage_or_selected": {
            str(key): int(value) for key, value in sorted(stage_counts.items())
        },
        "by_final_status": {
            str(key): int(value) for key, value in sorted(final_status_counts.items())
        },
    }
    configuration = {
        "text_normalization": {
            "unicode": "NFKC",
            "casefold": True,
            "regex_replace": r"[^0-9a-z]+",
            "regex_replacement": " ",
            "strip": True,
            "min_tokens": MIN_TOKENS,
        },
        "placeholder_values": list(PLACEHOLDER_VALUES),
        "label_mapping": dict(LABEL_MAPPING),
        "rating_to_label": {str(k): v for k, v in RATING_TO_LABEL.items()},
        "exact_group": {
            "id": "eg_ + first 16 hex of SHA-256(text_norm UTF-8)",
            "representative": "(review_date ASC, source_row ASC)",
            "label_conflict": "drop entire exact group; no majority voting",
            "short_text": "drop entire exact group when tokens < 2",
        },
        "minhash": {
            "shingle_size": SHINGLE_SIZE,
            "shingle_text": "text_norm with spaces removed",
            "base_hash": "BLAKE2b 64-bit, person=b'spot-minhash-v1'",
            "count": MINHASH_COUNT,
            "prime": MINHASH_PRIME,
            "seed": MINHASH_SEED,
            "A_formula": "1 + int.from_bytes(sha256(f'{seed}|A|{i}').digest()[:8], 'big') % (P - 1)",
            "B_formula": "int.from_bytes(sha256(f'{seed}|B|{i}').digest()[:8], 'big') % P",
            "h_formula": "(A_i * x + B_i) % P",
            "uses_python_hash": False,
        },
        "lsh": {
            "bands": LSH_BANDS,
            "rows_per_band": LSH_ROWS_PER_BAND,
            "jaccard_threshold": "17/20 = 0.85",
            "jaccard_integer_test": "20 * intersection >= 17 * union",
            "clustering": "union-find single linkage",
            "near_duplicate_representative": "(exact_group_min_date ASC, exact_group_kept_review_id ASC)",
            "mixed_label_rule": "drop entire cluster; no majority voting",
        },
        "split": {
            "anchor": "cluster_anchor_date = max_review_date",
            "max_review_date_scope": "latest raw review across all raw rows of all exact groups in cluster, including exact duplicates",
            "train": "cluster_anchor_date <= 2025-03-31 23:59:59",
            "validation": "2025-04-01 00:00:00 <= cluster_anchor_date <= 2025-08-31 23:59:59",
            "test": "cluster_anchor_date >= 2025-09-01 00:00:00",
            "cluster_integrity": "all raw rows of a cluster inherit exactly one split",
            "random_split": False,
            "groupkfold_for_final_dataset": "not required because one representative per cluster is retained",
        },
        "conflict_selection_note": "Label-conflict removal uses labels from the entire dataset, including validation/test periods; test is a retrospective cluster-based holdout after global label-aware cleaning.",
    }
    raw_label_counts = label_distribution(rows)
    return {
        "pipeline_version": PIPELINE_VERSION,
        "input": {
            "path": input_info.display_path,
            "sha256": input_info.sha256,
            "expected_sha256": EXPECTED_INPUT_SHA256,
            "size_bytes": input_info.size_bytes,
        },
        "environment": {
            "python_version": platform.python_version(),
            "python_full_version": sys.version,
            "unicode_database_version": unicodedata.unidata_version,
        },
        "configuration": configuration,
        "counts": counts,
        "raw_label_distribution": raw_label_counts,
        "eligible_exact_group_label_distribution": {
            label: int(Counter(g.label for g in eligible_groups).get(label, 0))
            for label in LABEL_MAPPING
        },
        "selected_label_distribution": label_distribution(selected_rows_list),
        "exact_conflict_period_statistics": finalized_conflict_stats(exact_conflict_stats),
        "near_duplicate_mixed_cluster_period_statistics": finalized_conflict_stats(
            mixed_cluster_stats
        ),
        "split_summary": {
            name: build_split_summary(name, rows, selected_rows_list, clusters)
            for name in SPLIT_NAMES
        },
    }


def write_outputs(
    processed_dir: Path,
    rows: list[RowRecord],
    clusters: list[ClusterRecord],
    manifest_base: Mapping[str, Any],
) -> dict[str, Any]:
    processed_dir.mkdir(parents=True, exist_ok=True)
    selected_rows = [row for row in rows if row.final_status == "selected"]
    dropped_rows = [row for row in rows if row.final_status != "selected"]

    with tempfile.TemporaryDirectory(
        prefix=".preprocessing_stage_", dir=processed_dir
    ) as temp_dir:
        stage = Path(temp_dir)
        (stage / "splits").mkdir(parents=True, exist_ok=True)
        (stage / "audit").mkdir(parents=True, exist_ok=True)
        outputs: dict[str, dict[str, Any]] = {}

        split_counts: dict[str, int] = {}
        for split_name in SPLIT_NAMES:
            split_rows = [row for row in selected_rows if row.split == split_name]
            relative = f"splits/{split_name}.csv"
            written = write_csv_rows(
                stage / relative,
                SPLIT_FIELDS,
                (split_record(row) for row in split_rows),
            )
            if written != len(split_rows):
                raise ValidationError(f"{split_name} split row count mismatch")
            split_counts[split_name] = written
            outputs[relative] = output_info(stage / relative, written)
        if sum(split_counts.values()) != len(selected_rows):
            raise ValidationError("Split files do not cover every selected row once")

        lineage_rel = "audit/spotify_lineage.csv"
        lineage_count = write_csv_rows(
            stage / lineage_rel,
            LINEAGE_FIELDS,
            (lineage_record(row) for row in rows),
        )
        if lineage_count != len(rows):
            raise ValidationError("Lineage CSV count differs from raw row count")
        outputs[lineage_rel] = output_info(stage / lineage_rel, lineage_count)

        selected_rel = "audit/spotify_selected.csv"
        selected_count = write_csv_rows(
            stage / selected_rel,
            LINEAGE_FIELDS,
            (lineage_record(row) for row in selected_rows),
        )
        if selected_count != len(selected_rows):
            raise ValidationError("Selected CSV count mismatch")
        outputs[selected_rel] = output_info(stage / selected_rel, selected_count)

        dropped_rel = "audit/spotify_dropped.csv"
        dropped_count = write_csv_rows(
            stage / dropped_rel,
            LINEAGE_FIELDS,
            (lineage_record(row) for row in dropped_rows),
        )
        if dropped_count != len(dropped_rows) or selected_count + dropped_count != len(rows):
            raise ValidationError("Selected + dropped row counts do not equal raw rows")
        outputs[dropped_rel] = output_info(stage / dropped_rel, dropped_count)

        clusters_rel = "audit/spotify_clusters.csv"
        sorted_clusters = sorted(clusters, key=lambda cluster: cluster.cluster_id)
        cluster_count = write_csv_rows(
            stage / clusters_rel,
            CLUSTER_FIELDS,
            (cluster_record_row(cluster) for cluster in sorted_clusters),
        )
        if cluster_count != len(clusters):
            raise ValidationError("Cluster CSV count mismatch")
        outputs[clusters_rel] = output_info(stage / clusters_rel, cluster_count)

        label_rel = "audit/label_mapping.json"
        write_json_file(stage / label_rel, LABEL_MAPPING)
        outputs[label_rel] = output_info(stage / label_rel)

        manifest: dict[str, Any] = dict(manifest_base)
        manifest["outputs"] = outputs
        manifest["manifest_note"] = (
            "Hashes cover every generated output except this manifest itself."
        )
        manifest_rel = "audit/preprocessing_manifest.json"
        write_json_file(stage / manifest_rel, manifest)

        publish_order = [*outputs.keys(), manifest_rel]
        for relative in publish_order:
            source = stage / relative
            destination = processed_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, destination)

    return manifest


def run_preprocessing(
    input_path: Path = DEFAULT_INPUT_PATH,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
) -> dict[str, Any]:
    rows, input_info = load_and_validate_input(input_path, EXPECTED_INPUT_SHA256)
    raw_row_count = len(rows)

    groups = build_exact_groups(rows)
    eligible_groups, exact_conflict_stats = process_exact_groups(rows, groups)
    clusters, lsh_stats = resolve_clusters(eligible_groups)
    groups_by_id = {group.group_id: group for group in groups}
    mixed_cluster_stats = apply_cluster_outcomes(rows, clusters, groups_by_id)

    validate_pipeline(rows, groups, eligible_groups, clusters, raw_row_count)

    manifest_base = build_manifest_base(
        rows=rows,
        groups=groups,
        eligible_groups=eligible_groups,
        clusters=clusters,
        input_info=input_info,
        exact_conflict_stats=exact_conflict_stats,
        mixed_cluster_stats=mixed_cluster_stats,
        lsh_stats=lsh_stats,
    )
    return write_outputs(processed_dir, rows, clusters, manifest_base)


def main() -> int:
    try:
        manifest = run_preprocessing()
    except PreprocessingError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    counts = manifest["counts"]
    print("Preprocessing selesai.")
    print(f"Raw rows: {counts['raw_rows']}")
    print(f"Selected rows: {counts['selected_rows']}")
    print(f"Dropped rows: {counts['dropped_rows']}")
    print(
        "Manifest: "
        + str(DEFAULT_PROCESSED_DIR / "audit" / "preprocessing_manifest.json")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



