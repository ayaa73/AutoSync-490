"""Step 20u: put several trained heads into ONE checkpoint file that every other script loads as usual.

    python scripts/make_ensemble.py --members checkpoints/A/best.pt checkpoints/B/best.pt --out checkpoints/ens

Writes <out>/best.pt = {"members": [full checkpoint of each head], "note": ...}. models.head.head_from_checkpoint
turns it into an EnsembleHead that averages the members' offset logits and match logits (a product of experts).
No training happens here. Members must be heads of the same input (33 channels), any width or architecture.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch  # noqa: E402

from autosync.models.head import head_from_checkpoint  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="+", required=True, help="best.pt of each head (at least 2)")
    ap.add_argument("--out", required=True, help="folder; best.pt is written inside")
    a = ap.parse_args()
    if len(a.members) < 2:
        sys.exit("an ensemble needs at least 2 members")
    cks = []
    for p in a.members:
        ck = torch.load(p, map_location="cpu")
        if "members" in ck:
            sys.exit(f"{p} is already an ensemble; give the single heads")
        head_from_checkpoint(ck, "cpu")                      # fails now, not later, when a file is not a head
        cks.append(ck)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"members": cks, "note": "ensemble of " + ", ".join(a.members)}, out / "best.pt")
    print(f"wrote {out / 'best.pt'} with {len(cks)} members")


if __name__ == "__main__":
    main()
