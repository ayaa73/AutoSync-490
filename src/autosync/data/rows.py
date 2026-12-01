"""Reading preprocessed.csv files from several people's crops (rabab's grid_proc, Aya's grid_proc_aya, AVA).

A speaker cropped by both people appears in two files (10 Nov: s26, s28, s29, part of s30). Every clip
must count once, or it would be trained on (and weighted) twice: one row per source_id, the first file
wins, and an ok row wins over a failed try.

Films whose original audio is delayed (found by scripts/sync_check.py, 11 Nov) are listed one per line in
an exclude file; their clips are dropped everywhere the file is passed (their "in sync" label is wrong).
Since 15 Nov the same file may also list single clip ids (scripts/clip_sync.py: clips without a clear in-sync face).
"""
import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set


def read_exclude(path: Optional[str]) -> Set[str]:
    if not path or not Path(path).exists():
        return set()
    return {ln.split("#")[0].strip() for ln in Path(path).read_text().splitlines() if ln.split("#")[0].strip()}


def read_pre(paths: Sequence[str], exclude: Optional[str] = None) -> List[Dict]:
    drop = read_exclude(exclude)
    best: Dict[str, Dict] = {}
    for p in paths:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("group") in drop or r.get("source_id") in drop:     # a film id or (15 Nov) a single clip id
                    continue
                sid = r["source_id"]
                if sid not in best or (r.get("status") == "ok" and best[sid].get("status") != "ok"):
                    best[sid] = r
    return list(best.values())
