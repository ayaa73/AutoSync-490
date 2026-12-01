"""Lever 1: find the source clips of each dataset and give each one its split unit.

GRID     speaker sN (from the folder name). Split unit: speaker.
CREMA-D  actor from the file name 1001_DFA_ANG_XX. Split unit: actor. Always test.
AVA      film id from the label files. Split unit: film. The 3-film pilot passed and the
         professor approved AVA (29 Oct), so it is used.

Folder layouts differ between mirrors, so the scanners search recursively and parse
IDs from names; check the counts they print against the dataset documentation.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

VIDEO_EXT = {".mpg", ".mpeg", ".mp4", ".avi", ".mov", ".mkv", ".flv"}


def _media_files(root: str):
    """Video files under root, skipping macOS zip junk (__MACOSX/ and ._ files)."""
    for p in sorted(Path(root).rglob("*")):
        if p.suffix.lower() in VIDEO_EXT and not p.name.startswith("._") and "__MACOSX" not in p.parts:
            yield p


def scan_grid(root: str) -> List[Dict[str, str]]:
    rows = []
    for p in _media_files(root):
        spk = next((q.name for q in p.parents if re.fullmatch(r"s\d+", q.name)), None)
        if spk is None:
            continue
        rows.append(dict(source_id=f"grid_{spk}_{p.stem}", dataset="grid", group=spk, speaker=spk,
                         session=p.stem, video_path=str(p), licence="CC BY 4.0"))
    return rows


CREMA_RE = re.compile(r"^(\d{4})_([A-Z]{3})_([A-Z]{3})_([A-Z]{2})$")


def scan_crema(root: str) -> List[Dict[str, str]]:
    rows = []
    for p in _media_files(root):
        m = CREMA_RE.match(p.stem)
        if not m:
            continue
        actor, sentence, emotion, intensity = m.groups()
        rows.append(dict(source_id=f"crema_{p.stem}", dataset="crema-d", group=actor, speaker=actor,
                         session=f"{sentence}_{emotion}_{intensity}", video_path=str(p),
                         licence="ODbL 1.0 + DbCL 1.0", split="test"))
    return rows


def ava_film_ids(label_dir: str) -> List[str]:
    """Film ids from AVA-ActiveSpeaker label files named <film>-activespeaker.csv."""
    return sorted({p.name.split("-activespeaker")[0] for p in Path(label_dir).rglob("*-activespeaker.csv")})
