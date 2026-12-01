"""Save and restore cropped GRID speakers (and AVA films, --key group) on Drive, one small file each (fix of 5 Nov).

Why: step 14 used to re-pack ALL crops into one big tar after every 100 clips. Each save needs room for
the old and the new copy, and every replaced copy goes to Drive's Trash, which still counts towards the
15 GB. Drive filled up, the save failed without an error, and after a disconnect the old tar came back,
so finished speakers were cropped again.

Now each speaker has its own tar (<dest>/<spk>.tar: its crops, audio and its rows of preprocessed.csv).
A finished speaker's file is never written again. Every save is checked (size on Drive = size on disk);
if it fails, the script says so loudly and exits with an error, so step 14 stops instead of going on.

  python scripts/grid_parts.py save    --data /content/data --name grid_proc_aya --speaker s25 --dest {PERSIST}/processed/grid_proc_aya_parts
  python scripts/grid_parts.py restore --data /content/data --name grid_proc_aya --dest {PERSIST}/processed/grid_proc_aya_parts
"""
import argparse
import csv
import os
import shutil
import sys
import tarfile
from collections import Counter
from pathlib import Path


def read_rows(path):
    if not Path(path).exists():
        return [], []
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        return list(r), list(r.fieldnames or [])


def write_rows(path, rows, fields):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def save(a):
    base = Path(a.data) / a.name
    rows, fields = read_rows(base / "preprocessed.csv")
    mine = [r for r in rows if r.get(a.key) == a.speaker]
    if not mine:
        print(f"{a.speaker}: nothing to save yet"); return 0
    write_rows(base / f"rows_{a.speaker}.csv", mine, fields)
    local = Path(a.tmp) / f"{a.speaker}.tar"
    local.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(local, "w") as t:
        t.add(base / f"rows_{a.speaker}.csv", arcname=f"{a.name}/rows_{a.speaker}.csv")
        for r in mine:
            for key in ("crop_path", "audio_path"):
                p = r.get(key)
                if p and Path(p).exists():
                    t.add(p, arcname=f"{a.name}/{Path(p).parent.name}/{Path(p).name}")
    dest = Path(a.dest)
    final, tmp = dest / f"{a.speaker}.tar", dest / f"{a.speaker}.tar.tmp"
    size = local.stat().st_size
    try:
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, tmp)
        ok = tmp.stat().st_size == size
        if ok:
            os.replace(tmp, final)
            ok = final.stat().st_size == size
    except OSError as e:
        print("error:", e)
        ok = False
    local.unlink()
    if not ok:
        print("\n" + "!" * 70 + f"\nSAVE TO DRIVE FAILED for {a.speaker}. Google Drive is probably full.\n"
              "Open drive.google.com -> Trash -> Empty trash, check the storage, then run START HERE and this cell again.\n"
              + "!" * 70, flush=True)
        try:
            tmp.unlink()
        except OSError:
            pass
        return 1
    ok_n = sum(r.get("status") == "ok" for r in mine)
    print(f"{a.speaker} saved to Drive: {ok_n} clips ok ({len(mine)} rows), {size / 1e6:.0f} MB, checked", flush=True)
    return 0


def restore(a):
    dest = Path(a.dest)
    base = Path(a.data) / a.name
    tars = sorted(dest.glob("*.tar")) if dest.exists() else []
    for p in tars:
        with tarfile.open(p) as t:
            members = [m for m in t.getmembers() if m.name.startswith(f"{a.name}/") and ".." not in m.name]
            t.extractall(a.data, members=members)
    if not tars and not (base / "preprocessed.csv").exists():
        return 0
    rows, fields = read_rows(base / "preprocessed.csv")
    for p in sorted(base.glob("rows_*.csv")):
        more, f2 = read_rows(p)
        rows += more
        fields += [f for f in f2 if f not in fields]
    best = {}
    for r in rows:                                  # one row per clip; an ok row wins over a failed try
        sid = r["source_id"]
        if sid not in best or (r.get("status") == "ok" and best[sid].get("status") != "ok"):
            best[sid] = r
    base.mkdir(parents=True, exist_ok=True)
    write_rows(base / "preprocessed.csv", list(best.values()), fields)
    n = Counter(r["speaker"] for r in best.values() if r.get("status") == "ok")
    print(f"{a.name}: restored {len(tars)} speaker files;", dict(sorted(n.items(), key=lambda x: (len(x[0]), x[0]))))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["save", "restore"])
    ap.add_argument("--data", default="/content/data")
    ap.add_argument("--name", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--speaker", help="the speaker (GRID) or film (AVA, with --key group) to save")
    ap.add_argument("--key", default="speaker", help="column that names the unit: speaker (GRID) or group (AVA film)")
    ap.add_argument("--tmp", default="/content/_parts")
    a = ap.parse_args()
    if a.cmd == "save" and not a.speaker:
        ap.error("save needs --speaker")
    sys.exit(save(a) if a.cmd == "save" else restore(a))


if __name__ == "__main__":
    main()
