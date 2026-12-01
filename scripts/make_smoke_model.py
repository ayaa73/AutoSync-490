"""SMOKE TEST ONLY: writes an UNTRAINED head (best.pt) and a placeholder calibrator (confidence.json), so the API /
Docker image can be started and exercised end to end without the real model files (CI, a first local try).
Its answers are meaningless. The real files come from Drive (see README, "Model files").

  python scripts/make_smoke_model.py --out models_smoke
  python scripts/make_smoke_model.py --out models_smoke --random-syncnet /opt/syncnet_python   # + random SyncNet/S3FD
"""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--random-syncnet", help="also write RANDOM SyncNet + S3FD weights into this syncnet_python folder "
                                             "(only where the real download is impossible)")
    a = ap.parse_args()
    import torch
    from autosync.eval.confidence import Calibrator
    from autosync.models.head import MatchOffsetHead

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.save({"model": MatchOffsetHead().state_dict(), "note": "SMOKE TEST ONLY: untrained"}, out / "best.pt")
    m1 = Calibrator("m1", mean=[0] * 6, std=[1] * 6, w=[0, 0, 0, 0, 0, 0, 0], theta=0.846, theta_match=0.6,
                    theta_nomatch=0.207, fitted_on="SMOKE TEST ONLY")
    g = Calibrator("gcc_phat", mean=[0, 0], std=[1, 1], w=[0, 1, 0], theta=0.9, fitted_on="SMOKE TEST ONLY")
    (out / "confidence.json").write_text(json.dumps({"m1": asdict(m1), "gcc_phat": asdict(g)}, indent=2))
    if a.random_syncnet:
        sn = Path(a.random_syncnet).resolve()
        sys.path.insert(0, str(sn))
        from SyncNetModel import S
        from detectors.s3fd.nets import S3FDNet
        (sn / "data").mkdir(exist_ok=True)
        torch.save(S(num_layers_in_fc_layers=1024).state_dict(), sn / "data" / "syncnet_v2.model")
        w = sn / "detectors" / "s3fd" / "weights"
        w.mkdir(parents=True, exist_ok=True)
        torch.save(S3FDNet(device="cpu").state_dict(), w / "sfd_face.pth")
    print("wrote SMOKE TEST ONLY model files to", out)


if __name__ == "__main__":
    main()
