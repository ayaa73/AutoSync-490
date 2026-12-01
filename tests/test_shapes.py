import numpy as np
import pytest

torch = pytest.importorskip("torch")
from autosync import constants as C
from autosync.models.head import MatchOffsetHead, count_parameters, decode, head_loss


def test_forward_shapes_and_params():
    m = MatchOffsetHead().eval()
    x = torch.randn(4, 33, 70)
    mask = torch.ones(4, 70, dtype=torch.bool)
    off, mt = m(x, mask)
    assert off.shape == (4, 31) and mt.shape == (4,)
    n = count_parameters(m)
    # 33*128*5+128 + 128*128*5+128 + 129 + 128*31+31 + 129
    assert n == 21248 + 82048 + 129 + 3999 + 129 == 107553


def test_padding_does_not_change_output():
    torch.manual_seed(0)
    m = MatchOffsetHead().eval()
    x = torch.randn(1, 33, 50)
    a = m(x, torch.ones(1, 50, dtype=torch.bool))
    xp = torch.cat([x, torch.randn(1, 33, 30)], dim=2)          # junk in the padded part
    mp = torch.cat([torch.ones(1, 50), torch.zeros(1, 30)], dim=1).bool()
    b = m(xp, mp)
    torch.testing.assert_close(a[0], b[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(a[1], b[1], atol=1e-5, rtol=1e-5)


def test_loss_ignores_offset_for_negatives():
    off = torch.randn(3, 31, requires_grad=True)
    mt = torch.randn(3, requires_grad=True)
    loss, parts = head_loss(off, mt, torch.tensor([15, -1, -1]), torch.tensor([1, 0, 0]))
    loss.backward()
    assert off.grad[1:].abs().sum() == 0 and off.grad[0].abs().sum() > 0


def test_decode_sign():
    off = torch.zeros(2, 31)
    off[0, 22] = 10   # k = +7
    off[1, 8] = 10    # k = -7
    tau, p = decode(off, torch.zeros(2), torch.tensor([100, 100]))
    torch.testing.assert_close(tau, torch.tensor([107 * 0.04, 93 * 0.04]))


def test_checkpoint_roundtrip(tmp_path):
    m = MatchOffsetHead().eval()
    x, mask = torch.randn(2, 33, 40), torch.ones(2, 40, dtype=torch.bool)
    torch.save(m.state_dict(), tmp_path / "h.pt")
    m2 = MatchOffsetHead().eval()
    m2.load_state_dict(torch.load(tmp_path / "h.pt"))
    torch.testing.assert_close(m(x, mask)[0], m2(x, mask)[0])


def test_overfit_one_batch():
    torch.manual_seed(0)
    m = MatchOffsetHead(dropout=0.0)
    x, mask = torch.randn(16, 33, 40), torch.ones(16, 40, dtype=torch.bool)
    c = torch.randint(0, 31, (16,))
    y = torch.ones(16, dtype=torch.long)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(300):
        loss, _ = head_loss(*m(x, mask), c, y)
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.05
