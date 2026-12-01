"""Cache frozen-SyncNet embeddings for every version of every clip in one split, then pack.

Inputs: preprocessed.csv from preprocess_grid.py (or the AVA equivalent), filtered to
status ok, the split given, and (for training) face coverage >= 0.9.

  python scripts/cache_embeddings.py --pre /content/data/grid_proc/preprocessed.csv --split train \
      --syncnet third_party/syncnet_python --musan /content/data/musan --rirs /content/data/RIRS_NOISES \
      --out /content/cache/train --packed /content/packed/train --per-speaker 300 --seed 0

Resuming and robustness: finished clips (one .npz each in --out) are skipped. Every clip writes
"start <id>" and "done <id>" to <out>/_progress.log before and after it is embedded. If Colab dies
in the middle of a clip, the next run finds a "start" without "done" and skips that clip (it is
reported, so the report can count it). A clip that raises an error is logged in _failed.txt and
skipped. --pack-only packs the clips already cached without embedding any new ones.
"""
import argparse
import csv
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync.augment.audio import NoiseBank  # noqa: E402
from autosync.augment.enhance import METHODS, wrap as enhance_wrap  # noqa: E402
from autosync.data.cache import (CacheConfig, build_clip_cache, build_noise_cache, npz_shapes,  # noqa: E402
                                 pack_split, save_clip_cache)


def read_crops(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()          # BGR, as SyncNet expects
        if not ok:
            break
        frames.append(f)
    return np.stack(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", required=True, nargs="+", help="one or more preprocessed.csv files")
    ap.add_argument("--split", required=True, choices=["train", "val", "calib", "test"])
    ap.add_argument("--syncnet", required=True)
    ap.add_argument("--musan")
    ap.add_argument("--rirs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--packed", required=True)
    ap.add_argument("--per-speaker", type=int, default=0)
    ap.add_argument("--min-coverage", type=float, default=0.9)
    ap.add_argument("--video-versions", type=int, default=2)
    ap.add_argument("--audio-versions", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights", help="fine-tuned SyncNet (M2) best.pt; default: the pretrained syncnet_v2.model")
    ap.add_argument("--exclude", help="file of film ids with a delayed audio track (sync_check.py --exclude-out); their clips are dropped")
    ap.add_argument("--io-threads", type=int, default=16, help="(20 Nov) parallel Drive reads when checking and packing")
    ap.add_argument("--enhance", default="none", choices=METHODS,
                    help="(21 Nov) clean the audio before SyncNet embeds it (augment/enhance.py). Needs its OWN --out and "
                         "--packed folders (names containing 'enh'), so cleaned and uncleaned embeddings never mix")
    ap.add_argument("--reuse-video", help="(22 Nov, 20e-4) folder of an earlier cache of the same clips: their video "
                    "embeddings are copied and only the sound is embedded again (much faster; no face crops are read)")
    ap.add_argument("--pack-only", action="store_true", help="pack the clips already cached, embed nothing new")
    ap.add_argument("--packed-backup", help="(19 Nov) a Drive folder: after packing, the packed split is copied there "
                                            "(a few big files); a restart with nothing new to embed copies it back "
                                            "instead of re-packing thousands of small files")
    a = ap.parse_args()
    if a.enhance != "none" and not ("enh" in a.out and "enh" in a.packed):
        sys.exit("--enhance needs separate folders: put 'enh' in both --out and --packed (e.g. cache_enh_dfn/train).")
    import soundfile as sf
    from autosync.models.syncnet import FrozenSyncNet

    from autosync.data.rows import read_pre
    rows = [r for r in read_pre(a.pre, a.exclude) if r.get("status") == "ok" and r["split"] == a.split]   # each clip once
    if a.split == "train":
        rows = [r for r in rows if float(r.get("face_coverage") or 1) >= a.min_coverage]
    if a.per_speaker:
        per, sel = Counter(), []
        for r in sorted(rows, key=lambda r: r["source_id"]):
            if per[r["speaker"]] < a.per_speaker:
                per[r["speaker"]] += 1
                sel.append(r)
        rows = sel
    print(f"{len(rows)} clips in split {a.split}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path, failed_path = out / "_progress.log", out / "_failed.txt"
    started, finished = set(), set()
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            kind, _, sid = line.partition(" ")
            (started if kind == "start" else finished).add(sid)
    crashed = {sid for sid in started - finished if not (out / f"{sid}.npz").exists()}
    failed = set(failed_path.read_text().split()) if failed_path.exists() else set()
    if crashed:
        print(f"skipping {len(crashed)} clip(s) that were running when Colab stopped: {sorted(crashed)}")
    if failed:
        print(f"skipping {len(failed)} clip(s) that raised an error before: {sorted(failed)}")
    todo = [r for r in rows if not (out / f"{r['source_id']}.npz").exists()
            and r["source_id"] not in crashed and r["source_id"] not in failed]
    print(f"{len(rows) - len(todo)} already cached or skipped, {0 if a.pack_only else len(todo)} to embed now")

    if a.packed_backup and (a.pack_only or not todo):
        bk = Path(a.packed_backup)
        if (bk / "index.json").exists():
            have = {p.name[:-4] for p in out.iterdir() if p.name.endswith(".npz") and not p.name.endswith(".tmp.npz")}
            want = {r["source_id"] for r in rows if r["source_id"] in have}
            packed_ids = {e["clip_id"] for e in json.loads((bk / "index.json").read_text())}
            if packed_ids - {"__noise__"} == want and "__noise__" in packed_ids:
                dst = Path(a.packed)
                if dst.exists():
                    shutil.rmtree(dst)
                print(f"copying the packed split back from {bk} ({len(want)} clips, no re-packing)", flush=True)
                shutil.copytree(bk, dst)
                print("packed to", a.packed)
                return
            print(f"packed copy in {bk} does not match the cached clips: packing again", flush=True)
    rng = np.random.default_rng([a.seed, ["train", "val", "calib", "test"].index(a.split)])
    bank = NoiseBank.from_dirs(a.musan, a.rirs, seed=a.seed)
    # babble and filler speech come only from this split (leakage rule)
    pool_idx = rng.choice(len(rows), size=min(60, len(rows)), replace=False)
    fillers = [(rows[i]["source_id"], sf.read(rows[i]["audio_path"], dtype="float32")[0]) for i in pool_idx]
    nz = out / "__noise__.npz"
    net = FrozenSyncNet(a.syncnet, a.weights) if (todo and not a.pack_only) or not nz.exists() else None
    net = enhance_wrap(net, a.enhance, fillers[0][1] if fillers else None)   # (21 Nov) no-op for "none"
    cfg = CacheConfig(video_versions=a.video_versions, audio_versions=a.audio_versions)
    if not a.pack_only:
        with open(log_path, "a") as log:
            for k, r in enumerate(todo):
                sid = r["source_id"]
                log.write(f"start {sid}\n"); log.flush(); os.fsync(log.fileno())
                try:
                    old = Path(a.reuse_video) / f"{sid}.npz" if a.reuse_video else None
                    vfrom = None
                    if old is not None and old.exists():
                        from autosync.data.cache import load_clip_cache
                        vfrom = dict(load_clip_cache(old))
                        frames = np.zeros(len(vfrom["face"]) + 4, np.uint8)   # only the frame count is needed
                    else:
                        frames = read_crops(r["crop_path"])
                    audio, sr = sf.read(r["audio_path"], dtype="float32")
                    n = min(len(frames), len(audio) // 640)
                    own = [x for s_, x in fillers if s_ != sid]   # never the clip's own audio
                    bank.speech = own
                    d = build_clip_cache(frames[:n], audio[:n * 640], rng, own, bank, net, a.split, cfg, video_from=vfrom)
                except Exception as e:  # logged and skipped; reported as a dropped clip
                    print(f"failed on {sid}: {e!r}", flush=True)
                    with open(failed_path, "a") as ff:
                        ff.write(sid + "\n")
                    d = None
                tmp = out / f"{sid}.tmp.npz"               # renamed when complete, so a crash never leaves half a file
                try:
                    if d is not None:
                        save_clip_cache(d, tmp)
                        os.replace(tmp, out / f"{sid}.npz")
                except OSError as e:                       # Drive full or gone: stop, never mark clips as failed
                    sys.exit("\n" + "!" * 70 + f"\nSAVING TO DRIVE FAILED ({e}). Google Drive is probably full.\n"
                             "Empty the Trash or free space, then run START HERE and this cell again "
                             "(it continues where it stopped).\n" + "!" * 70)
                log.write(f"done {sid}\n"); log.flush(); os.fsync(log.fileno())
                if k % 50 == 0:
                    print(f"{k} / {len(todo)} new clips (last: {sid})", flush=True)
    files, meta = [], []
    # (19 Nov) remember which files were already checked (name + size), so a restart after a Colab disconnect
    # does not read all of them from Drive again (that took ~30 min for 6,000 clips and was where Colab kept dropping)
    ok_path = out / "_checked.tsv"
    checked, known_shapes = {}, {}
    if ok_path.exists():
        for ln in ok_path.read_text().splitlines():
            parts = ln.split("\t")
            if len(parts) >= 2:
                checked[parts[0]] = parts[1]
            if len(parts) >= 3:                       # (19 Nov) array shapes too, so packing need not re-read headers
                try:
                    known_shapes[parts[0]] = {k: tuple(v) for k, v in json.loads(parts[2]).items()}
                except ValueError:
                    pass
    print(f"checking {len(rows)} saved clips before packing ({len(checked)} already checked earlier; "
          "reading the rest from Drive: slow)", flush=True)
    ok_f = open(ok_path, "a")
    # (20 Nov) the Drive files that still need a header read are read by 16 threads at once: Drive answers each small
    # file slowly (latency, not bandwidth), so parallel reads cut ~2.5 h for 6,000 files to a few minutes
    from concurrent.futures import ThreadPoolExecutor

    def _probe(r):
        dst = out / f"{r['source_id']}.npz"
        if not dst.exists():
            return r, dst, None, None
        size = str(dst.stat().st_size)
        if checked.get(dst.name) == size and dst.name in known_shapes:
            return r, dst, size, known_shapes[dst.name]
        try:
            return r, dst, size, npz_shapes(dst)
        except Exception:                            # damaged by an earlier crash: dropped below, redone next run
            return r, dst, size, "bad"

    with ThreadPoolExecutor(max_workers=a.io_threads) as ex:
        for q, (r, dst, size, sh) in enumerate(ex.map(_probe, rows)):
            if q and q % 500 == 0:
                print(f"  checked {q} / {len(rows)}", flush=True)
                ok_f.flush()
            if size is None:
                continue
            if sh == "bad":
                print(f"removing damaged cache file {dst.name}")
                dst.unlink()
                continue
            if dst.name not in known_shapes or checked.get(dst.name) != size:
                known_shapes[dst.name] = sh
                ok_f.write(f"{dst.name}\t{size}\t{json.dumps({k: list(v) for k, v in sh.items()})}\n")
            files.append(dst)
            meta.append({"clip_id": r["source_id"], "speaker": r["speaker"], "sentence": r.get("session", ""),
                         "split": a.split, "dataset": r["dataset"]})
    ok_f.close()
    print(f"packing {len(files)} of {len(rows)} clips")
    if not nz.exists():
        bank.speech = [x for _, x in fillers]
        save_clip_cache({"pad_frames": np.array(0), **build_noise_cache(rng, bank, net)}, nz)
    files.append(nz)
    meta.append({"clip_id": "__noise__", "speaker": "__noise__", "sentence": "", "split": a.split, "dataset": "noise"})
    shapes = [known_shapes.get(p.name) for p in files]
    pack_split(files, meta, Path(a.packed), shapes=shapes, io_threads=a.io_threads)
    print("packed to", a.packed)
    if a.packed_backup:
        bk = Path(a.packed_backup)
        tmp = bk.with_name(bk.name + ".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        print(f"saving a copy of the packed split to {bk} (big files: a restart then skips packing)", flush=True)
        try:
            shutil.copytree(a.packed, tmp)
            if bk.exists():
                shutil.rmtree(bk)
            os.replace(tmp, bk)
        except OSError as e:                      # Drive full: the run itself is fine, only the shortcut is missing
            print(f"could not save the packed copy ({e}); not needed, it only saves time after a disconnect")


if __name__ == "__main__":
    main()
