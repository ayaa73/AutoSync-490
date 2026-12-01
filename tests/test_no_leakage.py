import pytest

from autosync.data import splits as S


def grid_rows(assign):
    rows = []
    for spk, split in assign.items():
        for i in range(3):
            rows.append(dict(source_id=f"grid_{spk}_{i}", parent_id="", dataset="grid", speaker=spk, split=split))
    return rows


def test_grid_counts_and_disjoint():
    a = S.grid_splits(seed=0)
    assert len(a) == 33
    counts = {s: sum(v == s for v in a.values()) for s in S.GRID_COUNTS}
    assert counts == S.GRID_COUNTS == {"train": 17, "val": 3, "calib": 5, "test": 8}


def test_grid_seed_is_deterministic_and_changes_with_seed():
    assert S.grid_splits(seed=0) == S.grid_splits(seed=0)
    assert S.grid_splits(seed=0) != S.grid_splits(seed=1)


def test_gender_balance():
    genders = {s: ("F" if i % 2 else "M") for i, s in enumerate(S.GRID_SPEAKERS)}
    a = S.grid_splits(seed=0, genders=genders)
    for split, n in S.GRID_COUNTS.items():
        members = [s for s, v in a.items() if v == split]
        f = sum(genders[s] == "F" for s in members)
        assert len(members) == n
        assert abs(f - (n - f)) <= 1, (split, f, n - f)


def test_ava_split_by_film():
    train = [f"tr{i:03d}" for i in range(120)]
    val = [f"va{i:03d}" for i in range(33)]
    a = S.ava_splits(train, val, seed=0)
    c = {s: sum(v == s for v in a.values()) for s in ("train", "val", "calib", "test")}
    assert c == {"train": 40, "val": 5, "calib": 5, "test": 15}
    assert all(a[f] in ("unused", "test") for f in val)          # T2 comes from AVA's val split only
    assert all(a[f] != "test" for f in train)


def test_crema_is_test_only():
    a = S.crema_splits([str(1001 + i) for i in range(91)])
    assert set(a.values()) == {"test"} and len(a) == 91


def test_check_passes_on_clean_rows():
    rows = grid_rows(S.grid_splits(0))
    rows += [S.derive_row(rows[0], "shift+7", true_offset_s=0.28)]
    S.check_no_leakage(rows)


def test_speaker_in_two_splits_is_caught():
    rows = grid_rows(S.grid_splits(0))
    rows[1]["split"] = "test" if rows[0]["split"] != "test" else "train"
    with pytest.raises(S.LeakageError):
        S.check_no_leakage(rows)


def test_derived_row_cannot_change_split():
    rows = grid_rows(S.grid_splits(0))
    with pytest.raises(ValueError):
        S.derive_row(rows[0], "x", split="test")
    bad = S.derive_row(rows[0], "x")
    bad["split"] = "val" if rows[0]["split"] != "val" else "train"
    bad["speaker"] = "other"
    with pytest.raises(S.LeakageError):
        S.check_no_leakage(rows + [bad])


def test_crema_in_training_is_caught():
    rows = [dict(source_id="crema_1001_x", parent_id="", dataset="crema-d", speaker="1001", split="train")]
    with pytest.raises(S.LeakageError):
        S.check_no_leakage(rows)


def test_manifest_hash_is_stable(tmp_path):
    rows = grid_rows(S.grid_splits(0))
    h1 = S.write_manifest(rows, tmp_path / "a.csv")
    h2 = S.write_manifest(list(reversed(rows)), tmp_path / "b.csv")
    assert h1 == h2
    assert len(S.read_manifest(tmp_path / "a.csv")) == len(rows)
