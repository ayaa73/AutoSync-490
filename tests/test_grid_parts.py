"""Per-speaker Drive saving (5 Nov fix): save, restore, merge with old rows, and a loud failure."""
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["source_id", "speaker", "crop_path", "audio_path", "status"]


def run(*args):
    return subprocess.run([sys.executable, str(ROOT / "scripts/grid_parts.py"), *args], capture_output=True, text=True)


def make(data, name, rows):
    base = data / name
    (base / "crops").mkdir(parents=True, exist_ok=True)
    (base / "audio").mkdir(parents=True, exist_ok=True)
    out = []
    for sid, spk, st in rows:
        c, a = base / "crops" / f"{sid}.avi", base / "audio" / f"{sid}.wav"
        c.write_bytes(b"v" * 100); a.write_bytes(b"a" * 50)
        out.append(dict(source_id=sid, speaker=spk, crop_path=str(c), audio_path=str(a), status=st))
    with open(base / "preprocessed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(out)


def test_save_then_restore_on_a_fresh_machine(tmp_path):
    data, dest = tmp_path / "data", tmp_path / "drive" / "parts"
    make(data, "g", [("grid_s25_a", "s25", "ok"), ("grid_s25_b", "s25", "no_face_track"), ("grid_s32_a", "s32", "ok")])
    for spk in ("s25", "s32"):
        r = run("save", "--data", str(data), "--name", "g", "--speaker", spk, "--dest", str(dest), "--tmp", str(tmp_path / "t"))
        assert r.returncode == 0 and "checked" in r.stdout, r.stdout + r.stderr
    assert sorted(p.name for p in dest.iterdir()) == ["s25.tar", "s32.tar"]
    fresh = tmp_path / "fresh"                       # new Colab session: nothing on disk
    make(fresh, "g", [("grid_s15_a", "s15", "ok")])  # rows from the old big tar are kept
    r = run("restore", "--data", str(fresh), "--name", "g", "--dest", str(dest))
    assert r.returncode == 0, r.stderr
    with open(fresh / "g" / "preprocessed.csv") as f:
        rows = list(csv.DictReader(f))
    assert {r["source_id"] for r in rows} == {"grid_s15_a", "grid_s25_a", "grid_s25_b", "grid_s32_a"}
    assert (fresh / "g" / "crops" / "grid_s32_a.avi").exists()
    r = run("restore", "--data", str(fresh), "--name", "g", "--dest", str(dest))   # twice: no duplicates
    with open(fresh / "g" / "preprocessed.csv") as f:
        assert len(list(csv.DictReader(f))) == 4


def test_failed_save_is_loud(tmp_path):
    data = tmp_path / "data"
    make(data, "g", [("grid_s25_a", "s25", "ok")])
    blocker = tmp_path / "file"
    blocker.write_text("x")                          # destination "folder" is a file: the copy cannot happen
    r = run("save", "--data", str(data), "--name", "g", "--speaker", "s25", "--dest", str(blocker / "parts"),
            "--tmp", str(tmp_path / "t"))
    assert r.returncode == 1 and "SAVE TO DRIVE FAILED" in r.stdout


def test_ava_films_saved_by_group(tmp_path):
    data, dest = tmp_path / "data", tmp_path / "parts"
    base = data / "ava_proc"
    (base / "crops").mkdir(parents=True); (base / "audio").mkdir()
    rows = []
    for sid, film in [("ava_-5KQ_1", "-5KQ"), ("ava_-5KQ_2", "-5KQ"), ("ava_X_1", "X")]:
        c, a = base / "crops" / f"{sid}.avi", base / "audio" / f"{sid}.wav"
        c.write_bytes(b"v"); a.write_bytes(b"a")
        rows.append(dict(source_id=sid, speaker=f"{film}:e1", group=film, crop_path=str(c), audio_path=str(a), status="ok"))
    with open(base / "preprocessed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    r = run("save", "--data", str(data), "--name", "ava_proc", "--key", "group", "--speaker=-5KQ", "--dest", str(dest),
            "--tmp", str(tmp_path / "t"))
    assert r.returncode == 0 and "2 clips ok" in r.stdout, r.stdout + r.stderr
    assert [p.name for p in dest.iterdir()] == ["-5KQ.tar"]
