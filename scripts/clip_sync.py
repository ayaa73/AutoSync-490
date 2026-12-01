"""Clean the movie (AVA) and real-life (wild, prepare_wild.py) clips one by one: is the visible face really the voice we hear, in sync?

Step 16c checked 20 clips per film and removed films with a delayed sound. It also showed that most movie
clips have NO clear lip-sync signal (SyncNet confidence < 3: off-screen voice, side face, very short run)
or a clear signal at the wrong offset (the labelled face is not the one speaking). Training on such clips
teaches the model noise, and testing on them caps every method at about half right (19f, 15 Nov).

This script runs SyncNet's own rule on EVERY movie clip with its own sound (clean, no shift) and keeps a
clip only if the answer is clear (confidence >= --min-conf) and at offset 0 or +-1 frame. This is how
LRS2/LRS3/VoxCeleb were filtered. The result is a new exclude file = the film list + the noisy clip ids,
used for training AND evaluation ("AVA-clean"). Caveat for the report: the selection uses SyncNet, so on
AVA-clean SyncNet's clean-audio (C0) score is optimistic; C1/C2 and the head-vs-SyncNet comparison stay fair.

Resumable: one row per clip is appended to --out-csv (on Drive) as it goes.

  python scripts/clip_sync.py --pre /content/data/ava_proc/preprocessed.csv --exclude ava_exclude.txt \
      --syncnet third_party/syncnet_python --out-csv ava_clip_sync.csv --clean-exclude-out ava_exclude_clean.txt
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync import constants as C  # noqa: E402
from autosync.data.rows import read_exclude, read_pre  # noqa: E402

FIELDS = ["source_id", "group", "split", "n_frames", "delta", "conf"]


def is_clean(delta, conf, min_conf):
    return conf != "" and float(conf) >= min_conf and abs(int(delta)) <= 1


def write_exclude(path, base_exclude, rows, min_conf):
    """Film ids from the base file + every checked clip that is not clean (unclear or off-sync)."""
    films = sorted(read_exclude(base_exclude))
    bad = sorted(r["source_id"] for r in rows if not is_clean(r["delta"], r["conf"], min_conf))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for g in films:
            f.write(f"{g}  # film: delayed sound (16c)\n")
        for s in bad:
            f.write(f"{s}  # clip: no clear in-sync face (clip_sync)\n")
    return len(films), len(bad)


def summary(rows, min_conf):
    out = {}
    for sp in sorted({r["split"] for r in rows}):
        rs = [r for r in rows if r["split"] == sp]
        clear = [r for r in rs if r["conf"] != "" and float(r["conf"]) >= min_conf]
        clean = [r for r in clear if abs(int(r["delta"])) <= 1]
        out[sp] = {"clips": len(rs), "clear": len(clear), "clean": len(clean)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", required=True, nargs="+")
    ap.add_argument("--exclude", help="film exclude file from step 16c (those films are skipped and kept excluded)")
    ap.add_argument("--syncnet", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--clean-exclude-out", required=True)
    ap.add_argument("--min-conf", type=float, default=3.0)
    ap.add_argument("--splits", default="train,val,calib", help="the test films are never looked at before the freeze")
    a = ap.parse_args()
    import soundfile as sf
    from autosync.models.syncnet import FrozenSyncNet, syncnet_demo_offset
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cache_embeddings import read_crops

    splits = a.splits.split(",")
    rows = [r for r in read_pre(a.pre, a.exclude) if r.get("status") == "ok" and r["split"] in splits
            and (r.get("dataset") in ("ava", "wild") or r["source_id"].startswith(("ava", "wild")))]
    out = Path(a.out_csv)
    done = {}
    if out.exists():
        done = {r["source_id"]: r for r in csv.DictReader(open(out))}
    todo = [r for r in rows if r["source_id"] not in done]
    print(f"{len(rows)} movie clips (splits {a.splits}), {len(done)} already checked, {len(todo)} to check", flush=True)
    if todo:
        net = FrozenSyncNet(a.syncnet)
        new = not out.exists()
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            for k, r in enumerate(todo, 1):
                rec = {"source_id": r["source_id"], "group": r["group"], "split": r["split"], "delta": "", "conf": ""}
                try:
                    frames = read_crops(r["crop_path"])
                    audio, _ = sf.read(r["audio_path"], dtype="float32")
                    n = min(len(frames), len(audio) // C.SAMPLES_PER_FRAME)
                    rec["n_frames"] = n
                    v = net.embed_video(frames[:n])
                    e = net.embed_audio(audio[: n * C.SAMPLES_PER_FRAME])
                    m = min(len(v), len(e))
                    if m >= 5:
                        delta, conf = syncnet_demo_offset(v[:m], e[:m], vshift=15)
                        rec.update(delta=int(delta), conf=round(float(conf), 3))
                except Exception as ex:                      # an unreadable clip counts as not clean
                    print(f"  could not read {r['source_id']}: {ex!r}", flush=True)
                w.writerow(rec)
                done[r["source_id"]] = {k2: str(v2) for k2, v2 in rec.items()}
                if k % 100 == 0:
                    f.flush()
                    print(f"  checked {k} / {len(todo)}", flush=True)
    keep = {r["source_id"] for r in rows}
    checked = [r for s, r in done.items() if s in keep]
    n_f, n_bad = write_exclude(a.clean_exclude_out, a.exclude, checked, a.min_conf)
    print(f"\nwrote {a.clean_exclude_out}: {n_f} films + {n_bad} noisy clips left out")
    print("| split | movie clips | clear answer | clean (clear AND offset 0 or +-1) |")
    print("|---|---|---|---|")
    for sp, s in summary(checked, a.min_conf).items():
        print(f"| {sp} | {s['clips']} | {s['clear']} | {s['clean']} ({100 * s['clean'] / max(1, s['clips']):.0f} %) |")
    lens = Counter(min(int(int(r["n_frames"] or 0) / C.FPS), 10) for r in checked if r.get("n_frames") not in (None, ""))
    clean_lens = Counter(min(int(int(r["n_frames"] or 0) / C.FPS), 10) for r in checked
                         if r.get("n_frames") not in (None, "") and is_clean(r["delta"], r["conf"], a.min_conf))
    print("\nclip length (s) | clips | clean share")
    for s in sorted(lens):
        print(f"{s:>3d}{'+' if s == 10 else ' '}            | {lens[s]:5d} | {clean_lens[s] / lens[s]:.2f}")


if __name__ == "__main__":
    main()
