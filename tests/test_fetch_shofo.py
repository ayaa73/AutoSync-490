"""Shofo sampling (17 Nov): filters, seeded sample, file paths, and that our TikTok test ids are never used."""
import os
import sys
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fetch_shofo as F  # noqa: E402


def meta():
    rows = []
    for i in range(50):
        rows.append({"video_id": 7200000000000000000 + i, "duration_ms": 60000 if i % 5 else 5000, "has_audio": i != 3,
                     "has_music": i == 4, "language": "en"})
    return pd.DataFrame(rows)


def test_pick_filters_and_is_stable():
    skip = {str(7200000000000000000 + 7)}
    a = F.pick(meta(), 10, 0, 20, 180, skip)
    b = F.pick(meta(), 10, 0, 20, 180, skip)
    assert list(a["video_id"]) == list(b["video_id"]) and len(a) == 10
    assert (a["duration_ms"] >= 20000).all() and a["has_audio"].all() and not a["has_music"].any()
    assert str(7200000000000000000 + 7) not in set(a["video_id"].astype(str))


def test_file_path_inside_repo():
    assert F.file_of({"video_id": 7234, "file_name": "7234.mp4"}) == "videos/72/7234.mp4"
    assert F.file_of({"video_id": 7234, "file_name": "videos/72/7234.mp4"}) == "videos/72/7234.mp4"
    assert F.file_of({"video_id": 7234}) == "videos/72/7234.mp4"


def test_test_clip_ids_found_in_file_names(tmp_path):
    (tmp_path / "ssstik.io_7301234567890123456.mp4").write_bytes(b"")
    (tmp_path / "podcast clip.mp4").write_bytes(b"")
    assert F.ids_in([tmp_path]) == {"7301234567890123456"}


def test_raising_n_keeps_the_first_sample():
    """(17 Nov) 200 -> 400: the first sample is a subset of the larger one (same seed), so nothing is redone."""
    m = pd.DataFrame([{"video_id": 7200000000000000000 + i, "duration_ms": 60000, "has_audio": True,
                       "has_music": False, "language": "en"} for i in range(500)])
    small = set(F.pick(m, 200, 0, 20, 180, set())["video_id"])
    big = set(F.pick(m, 400, 0, 20, 180, set())["video_id"])
    assert small <= big and len(big) == 400


def test_resume_finds_videos_saved_without_the_sh_prefix(tmp_path):
    """(18 Nov) prepare_wild saves Shofo ids WITHOUT 'sh'; a rerun must still see them as done."""
    import subprocess
    pytest.importorskip("huggingface_hub")
    from prepare_wild import video_id
    ids = ["7602377254231919927", "6803498937131994374"]
    lst = tmp_path / "list.csv"
    lst.write_text("video_id,path,duration_s\n" + "".join(f"{i},videos/{i[:2]}/{i}.mp4,60\n" for i in ids))
    out = tmp_path / "wild_proc"
    out.mkdir()
    rows = "".join(f"wild_{video_id(i + '.mp4')}_t0_0,{video_id(i + '.mp4')},train,ok,Shofo talking-head dataset\n" for i in ids)
    (out / "preprocessed.csv").write_text("source_id,group,split,status,licence\n" + rows)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "fetch_shofo.py"), "--list", str(lst), "--n", "2",
                        "--syncnet", "x", "--out", str(out), "--parts", str(tmp_path / "parts")],
                       capture_output=True, text=True, env={**os.environ, "HF_TOKEN": "x"})
    assert "2 already done, 0 to do" in r.stdout, r.stdout + r.stderr
    assert "2 clips in total (2 train, 0 val)" in r.stdout


def test_test_list_never_overlaps_the_training_list():
    """(18 Nov) the held-out Shofo TEST sample excludes the training list, and the other way round."""
    m = meta()
    train = F.pick(m, 20, 0, 20, 180, set())
    test = F.pick(m, 10, 1, 20, 180, set(train["video_id"].astype(str)))
    assert not set(train["video_id"].astype(str)) & set(test["video_id"].astype(str))
    assert len(test) == 10
