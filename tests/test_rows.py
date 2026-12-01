"""A speaker cropped by both rabab and Aya must count once."""
import csv

from autosync.data.rows import read_pre


def write(p, rows):
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["source_id", "speaker", "split", "status"])
        w.writeheader()
        w.writerows(rows)


def test_duplicate_speaker_counted_once(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    write(a, [{"source_id": "grid_s26_1", "speaker": "s26", "split": "train", "status": "ok"},
              {"source_id": "grid_s30_1", "speaker": "s30", "split": "train", "status": "no_face"}])
    write(b, [{"source_id": "grid_s26_1", "speaker": "s26", "split": "train", "status": "ok"},
              {"source_id": "grid_s30_1", "speaker": "s30", "split": "train", "status": "ok"},
              {"source_id": "grid_s31_1", "speaker": "s31", "split": "train", "status": "ok"}])
    rows = read_pre([a, b])
    assert sorted(r["source_id"] for r in rows) == ["grid_s26_1", "grid_s30_1", "grid_s31_1"]
    assert all(r["status"] == "ok" for r in rows)          # the ok try wins over the failed one


def test_no_strong_aug_keeps_only_version_0():
    from autosync.train.head_data import PackedSplit
    ps = object.__new__(PackedSplit)
    ps.index = [{"w": {"v/C1/0": 0, "v/C1/1": 0, "a/C1/0": 0, "a/C1/1": 0, "a/base/0": 0}}]
    ps.max_versions = 0
    assert ps.versions(0, "v/C1") == ["v/C1/0", "v/C1/1"]
    ps.max_versions = 1
    assert ps.versions(0, "v/C1") == ["v/C1/0"] and ps.versions(0, "a/base") == ["a/base/0"]


def test_excluded_film_is_dropped(tmp_path):
    p = tmp_path / "ava.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["source_id", "group", "speaker", "split", "status"])
        w.writeheader()
        w.writerow({"source_id": "ava_A_1", "group": "-FaXLcSFjUI", "speaker": "x", "split": "train", "status": "ok"})
        w.writerow({"source_id": "ava_B_1", "group": "2fwni_Kjf2M", "speaker": "y", "split": "train", "status": "ok"})
    ex = tmp_path / "ava_exclude.txt"
    ex.write_text("2fwni_Kjf2M  # sync_check: constant audio delay\n")
    assert [r["group"] for r in read_pre([p], str(ex))] == ["-FaXLcSFjUI"]
    assert len(read_pre([p], str(tmp_path / "missing.txt"))) == 2
