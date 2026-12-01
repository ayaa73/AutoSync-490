"""Lever 5: leakage-free splits (plan v6, section 03).

Rules
- Split by speaker (GRID) or by film (AVA) *before* any shifted copy, negative
  or augmented version is made. Derived examples inherit their source's split.
- CREMA-D is never split: every actor is in the test split (T-CREMA). It is
  never used for training, validation or calibration.
- IDs are chosen with a fixed seed, balanced by gender where gender is known.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

GRID_COUNTS = {"train": 17, "val": 3, "calib": 5, "test": 8}
# AVA films: train/val/calib come from AVA's own *train* split; T2 comes from AVA's *val* split.
AVA_TRAIN_POOL_COUNTS = {"train": 40, "val": 5, "calib": 5}
AVA_TEST_COUNT = 15

# GRID has speakers s1..s34; s21 has no video, which leaves 33.
GRID_SPEAKERS = [f"s{i}" for i in range(1, 35) if i != 21]


def _share(n: int, sizes: Mapping[str, int]) -> Dict[str, int]:
    """Split n slots among groups in proportion to sizes (largest-remainder rounding)."""
    total = sum(sizes.values())
    raw = {g: n * s / total for g, s in sizes.items()}
    out = {g: int(r) for g, r in raw.items()}
    for g in sorted(raw, key=lambda g: (raw[g] - out[g], g), reverse=True)[: n - sum(out.values())]:
        out[g] += 1
    return out


def assign_groups(
    ids: Sequence[str],
    counts: Mapping[str, int],
    seed: int,
    strata: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """Assign each id (speaker or film) to exactly one split.

    counts: number of ids per split, in order; must sum to len(ids).
    strata: optional id -> stratum (e.g. gender). Each split takes its ids from
    every stratum in proportion to what is left, so each split is balanced.
    Without strata (or if any id has none) the assignment is a seeded shuffle.
    """
    ids = sorted(set(ids))
    if sum(counts.values()) != len(ids):
        raise ValueError(f"counts sum to {sum(counts.values())} but there are {len(ids)} ids")
    rng = random.Random(seed)
    use_strata = bool(strata) and all(strata.get(i) for i in ids)
    groups: Dict[str, List[str]] = defaultdict(list)
    for i in ids:
        groups[strata[i] if use_strata else "all"].append(i)
    for g in sorted(groups):
        rng.shuffle(groups[g])
    out = {}
    for split, n in counts.items():
        take = _share(n, {g: len(v) for g, v in groups.items() if v})
        for g, m in take.items():
            for i in groups[g][:m]:
                out[i] = split
            groups[g] = groups[g][m:]
    return out


def grid_splits(seed: int = 0, genders: Optional[Mapping[str, str]] = None,
                speakers: Sequence[str] = GRID_SPEAKERS) -> Dict[str, str]:
    return assign_groups(speakers, GRID_COUNTS, seed, genders)


def ava_splits(train_films: Sequence[str], val_films: Sequence[str], seed: int = 0) -> Dict[str, str]:
    """40/5/5 films from AVA's train split, 15 films from AVA's val split as T2.

    Films not chosen are marked 'unused' so they can't drift into any split later.
    """
    train_films, val_films = sorted(set(train_films)), sorted(set(val_films))
    if set(train_films) & set(val_films):
        raise ValueError("a film is in both AVA train and val lists")
    need = sum(AVA_TRAIN_POOL_COUNTS.values())
    if len(train_films) < need or len(val_films) < AVA_TEST_COUNT:
        raise ValueError(f"need {need} AVA train films and {AVA_TEST_COUNT} val films, "
                         f"got {len(train_films)} and {len(val_films)}")
    rng = random.Random(seed)
    chosen = rng.sample(train_films, need)
    counts = dict(AVA_TRAIN_POOL_COUNTS)
    out = {f: "unused" for f in train_films + val_films}
    out.update(assign_groups(chosen, counts, seed))
    for f in random.Random(seed + 1).sample(val_films, AVA_TEST_COUNT):
        out[f] = "test"
    return out


def crema_splits(actors: Iterable[str]) -> Dict[str, str]:
    """CREMA-D is held out completely: every actor is test."""
    return {a: "test" for a in actors}


# ----------------------------------------------------------------------------- manifests

MANIFEST_FIELDS = [
    "source_id", "parent_id", "dataset", "group", "speaker", "session", "video_path", "audio_path",
    "duration_s", "orig_fps", "sample_rate", "true_offset_s", "mode", "level", "split",
    "face_coverage", "licence", "params",
]


@dataclass
class LeakageError(Exception):
    message: str

    def __str__(self):
        return self.message


def check_no_leakage(rows: Sequence[Mapping[str, str]]) -> None:
    """Raise LeakageError if any rule is broken.

    1. Each (dataset, speaker) and each (dataset, group) is in exactly one split.
       group is the split unit: the speaker for GRID and CREMA-D, the film for AVA.
    2. Each source_id is in exactly one split.
    3. Every derived row (parent_id set) is in its parent's split.
    4. CREMA-D rows are only ever in 'test'.
    """
    speaker_split: Dict[tuple, set] = defaultdict(set)
    source_split: Dict[str, set] = defaultdict(set)
    for r in rows:
        speaker_split[(r["dataset"], r["speaker"])].add(r["split"])
        speaker_split[(r["dataset"], "group:" + (r.get("group") or r["speaker"]))].add(r["split"])
        source_split[r["source_id"]].add(r["split"])
        if r["dataset"].lower().startswith("crema") and r["split"] != "test":
            raise LeakageError(f"CREMA-D row {r['source_id']} is in split {r['split']}")
    for k, s in speaker_split.items():
        if len(s) > 1:
            raise LeakageError(f"speaker or group {k} appears in splits {sorted(s)}")
    for k, s in source_split.items():
        if len(s) > 1:
            raise LeakageError(f"source {k} appears in splits {sorted(s)}")
    for r in rows:
        p = r.get("parent_id") or ""
        if p:
            if p not in source_split:
                raise LeakageError(f"derived row {r['source_id']} has unknown parent {p}")
            if r["split"] not in source_split[p]:
                raise LeakageError(f"derived row {r['source_id']} is in {r['split']} but its parent is in "
                                   f"{sorted(source_split[p])}")


def derive_row(parent: Mapping[str, str], suffix: str, **changes) -> Dict[str, str]:
    """Make a shifted / augmented / negative example from a source row. The split is
    always copied from the parent and cannot be overridden."""
    if "split" in changes:
        raise ValueError("a derived row always keeps its parent's split")
    row = dict(parent)
    row.update({k: (json.dumps(v, sort_keys=True) if isinstance(v, dict) else str(v)) for k, v in changes.items()})
    row["parent_id"] = parent["source_id"]
    row["source_id"] = f"{parent['source_id']}__{suffix}"
    return row


def write_manifest(rows: Sequence[Mapping[str, str]], path: Path) -> str:
    """Write a CSV manifest (sorted, fixed columns) and return its SHA-256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: r["source_id"])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in MANIFEST_FIELDS})
    return sha256_file(path)


def read_manifest(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
