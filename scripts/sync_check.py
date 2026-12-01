"""AVA checkpoint, part 2: are the crops and their audio really in sync?

For N random clips, SyncNet's own rule (min mean distance over shifts -15..+15) finds the offset
between the crop and its own audio. Clean, in-sync data gives offset 0 (or +-1) for most clips with
a clear confidence. A film whose clips sit at another offset has a film-level audio delay and is
listed so it can be left out (report it). Low-confidence clips (e.g. off-screen voice) are counted
separately, not judged.

  python scripts/sync_check.py --pre /content/data/ava_proc/preprocessed.csv --syncnet third_party/syncnet_python
"""
import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync import constants as C  # noqa: E402
from autosync.models.syncnet import FrozenSyncNet, syncnet_demo_offset  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cache_embeddings import read_crops  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", required=True, nargs="+")
    ap.add_argument("--syncnet", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--min-conf", type=float, default=3.0, help="SyncNet confidence below this = no clear answer")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-film", type=int, default=0, help="check this many clips of EVERY film (instead of --n in total)")
    ap.add_argument("--exclude-out", help="add the flagged films to this file (one id per line); training and "
                                          "evaluation leave them out with --exclude")
    a = ap.parse_args()
    import soundfile as sf
    rows = []
    for p in a.pre:
        with open(p) as f:
            rows += [r for r in csv.DictReader(f) if r.get("status") == "ok"]
    if a.per_film:
        by = defaultdict(list)
        for r in rows:
            by[r["group"]].append(r)
        rng = random.Random(a.seed)
        rows = [r for g in sorted(by) for r in rng.sample(by[g], min(a.per_film, len(by[g])))]
    else:
        rows = random.Random(a.seed).sample(rows, min(a.n, len(rows)))
    net = FrozenSyncNet(a.syncnet)
    per_group = defaultdict(list)
    for r in rows:
        frames = read_crops(r["crop_path"])
        audio, _ = sf.read(r["audio_path"], dtype="float32")
        n = min(len(frames), len(audio) // C.SAMPLES_PER_FRAME)
        v = net.embed_video(frames[:n])
        e = net.embed_audio(audio[: n * C.SAMPLES_PER_FRAME])
        m = min(len(v), len(e))
        delta, conf = syncnet_demo_offset(v[:m], e[:m], vshift=15)
        per_group[r["group"]].append((delta, conf))
    print("| Film / group | clips | clear (conf >= %.0f) | offset 0 or +-1 among clear | median offset of clear |" % a.min_conf)
    print("|---|---|---|---|---|")
    clear_all, good_all, flagged = 0, 0, []
    for g, xs in sorted(per_group.items()):
        d = np.array([x for x, c in xs if c >= a.min_conf])
        good = int((np.abs(d) <= 1).sum())
        clear_all += len(d); good_all += good
        med = float(np.median(d)) if len(d) else float("nan")
        if len(d) >= 3 and abs(med) > 1:
            flagged.append(g)
        print(f"| {g} | {len(xs)} | {len(d)} | {good}/{len(d)} | {med:+.0f} |")
    print(f"\nall: {good_all}/{clear_all} clear clips at offset 0 or +-1 "
          f"({100 * good_all / max(1, clear_all):.0f} %); {len(rows) - clear_all} clips without a clear answer")
    print("films with a constant audio delay (leave out):", flagged or "none")
    if a.exclude_out:
        from autosync.data.rows import read_exclude
        old = read_exclude(a.exclude_out)
        Path(a.exclude_out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.exclude_out, "a") as f:
            for g in flagged:
                if g not in old:
                    f.write(f"{g}  # sync_check: constant audio delay\n")
        print("exclude file:", a.exclude_out, "->", sorted(old | set(flagged)))


if __name__ == "__main__":
    main()
