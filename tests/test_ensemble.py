"""25 Nov (step 20u): ensemble of trained heads."""
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from autosync.models.head import EnsembleHead, MatchOffsetHead, head_from_checkpoint, load_head

ROOT = Path(__file__).resolve().parents[1]


def _inputs():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(3, 33, 20, generator=g)
    mask = torch.ones(3, 20, dtype=torch.bool)
    mask[1, 15:] = False
    return x, mask


def _save(path, seed, hidden=128):
    torch.manual_seed(seed)
    m = MatchOffsetHead(hidden=hidden)
    torch.save({"model": m.state_dict(), "config": {"hidden": hidden}}, path)
    return m


def test_ensemble_averages_the_members_logits(tmp_path):
    a, b = _save(tmp_path / "a.pt", 1), _save(tmp_path / "b.pt", 2)
    ens = EnsembleHead([a.eval(), b.eval()]).eval()
    x, mask = _inputs()
    with torch.no_grad():
        (oa, ma), (ob, mb), (oe, me) = a(x, mask), b(x, mask), ens(x, mask)
    assert torch.allclose(oe, (oa + ob) / 2, atol=1e-6) and torch.allclose(me, (ma + mb) / 2, atol=1e-6)


def test_one_member_ensemble_equals_the_member(tmp_path):
    a = _save(tmp_path / "a.pt", 1).eval()
    x, mask = _inputs()
    with torch.no_grad():
        o1, m1 = a(x, mask)
        o2, m2 = EnsembleHead([a]).eval()(x, mask)
    assert torch.allclose(o1, o2) and torch.allclose(m1, m2)


def test_make_ensemble_file_loads_like_any_checkpoint_and_mixes_widths(tmp_path):
    _save(tmp_path / "a.pt", 1)
    _save(tmp_path / "b.pt", 2, hidden=64)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_ensemble.py"), "--members", str(tmp_path / "a.pt"),
                        str(tmp_path / "b.pt"), "--out", str(tmp_path / "ens")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    model = load_head(str(tmp_path / "ens" / "best.pt"))
    assert isinstance(model, EnsembleHead) and len(model.heads) == 2
    x, mask = _inputs()
    with torch.no_grad():
        o, m = model(x, mask)
    assert o.shape == (3, 31) and m.shape == (3,)
    assert isinstance(head_from_checkpoint(torch.load(tmp_path / "ens" / "best.pt")), EnsembleHead)


def test_comma_separated_paths_make_an_ensemble(tmp_path):
    _save(tmp_path / "a.pt", 1)
    _save(tmp_path / "b.pt", 2)
    assert isinstance(load_head(f"{tmp_path / 'a.pt'},{tmp_path / 'b.pt'}"), EnsembleHead)
    assert isinstance(load_head(str(tmp_path / "a.pt")), MatchOffsetHead)


def test_make_ensemble_needs_two_members(tmp_path):
    _save(tmp_path / "a.pt", 1)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_ensemble.py"), "--members", str(tmp_path / "a.pt"),
                        "--out", str(tmp_path / "ens")], capture_output=True, text=True)
    assert r.returncode != 0
