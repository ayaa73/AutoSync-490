"""M2: fine-tune SyncNet's encoders on the train split (plan v6, section 04; professor approved 29 Oct).

Plan settings: AdamW, lr 1e-5 (tune {1e-5, 3e-5} on Val), weight decay 0.01, at most 10 epochs,
early stopping patience 5, batch of 16 clips. The pretrained model is scored on the same Val set
first (epoch -1), so the report shows exactly what fine-tuning changed. best.pt is a plain
state_dict like syncnet_v2.model: pass it as --weights to check_syncnet.py (it must still pass the
demo check), cache_embeddings.py (re-embed every split) and evaluate.py, then retrain the head.

  python scripts/finetune_syncnet.py --pre /content/data/grid_proc/preprocessed.csv \
      --syncnet third_party/syncnet_python --musan /content/data/noise_small/musan \
      --rirs /content/data/noise_small/rirs --out /content/drive/MyDrive/autosync/checkpoints/m2_grid_seed0
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync.augment.audio import NoiseBank  # noqa: E402
from autosync.models.syncnet import load_syncnet  # noqa: E402
from autosync.train import finetune as FT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", required=True, nargs="+", help="preprocessed.csv files (GRID, AVA)")
    ap.add_argument("--exclude", help="file of film ids with a delayed audio track (sync_check.py --exclude-out)")
    ap.add_argument("--syncnet", required=True)
    ap.add_argument("--musan")
    ap.add_argument("--rirs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--clips-per-batch", type=int, default=16)
    ap.add_argument("--windows-per-clip", type=int, default=4)
    ap.add_argument("--steps-per-epoch", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--per-speaker", type=int, default=300)
    ap.add_argument("--n-val", type=int, default=40, help="val clips scored at C0, C1, C2 each epoch")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--ffmpeg-aug", action="store_true", help="also use codec round trips in training (slower)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop after this many steps")
    ap.add_argument("--negatives", default="all", choices=["all", "in-clip"],
                    help="in-clip: only the 30 shifted windows of the same clip (pure timing objective)")
    ap.add_argument("--allow-cpu", action="store_true", help="run without a GPU (days instead of hours)")
    ap.add_argument("--train-only", default="all", choices=["all", "fc"],
                    help="fc (17 Nov): partial fine-tune, only the last fully connected layers of both encoders "
                         "(netfclip, netfcaud) learn; the convolution layers stay as pretrained (less forgetting)")
    a = ap.parse_args()
    if not torch.cuda.is_available() and not (a.allow_cpu or a.max_steps):
        sys.exit("NO GPU: Runtime -> Change runtime type -> T4 GPU -> Save, then START HERE and this cell again.")

    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train_rows = FT.read_rows(a.pre, "train", a.per_speaker, min_coverage=0.9, exclude=a.exclude)
    val_rows = FT.read_rows(a.pre, "val", a.per_speaker, exclude=a.exclude)
    bank = NoiseBank.from_dirs(a.musan, a.rirs, seed=a.seed)
    print(f"train clips {len(train_rows)}, val clips {len(val_rows)}, device {device}", flush=True)

    net = load_syncnet(a.syncnet, None, device)
    net.eval()                                     # BatchNorm statistics stay frozen; weights still train
    scale = torch.nn.Parameter(FT.init_scale().detach().to(device))   # a leaf on the GPU (Parameter.to() is not)
    if a.train_only == "fc":
        for name, p in net.named_parameters():
            p.requires_grad_(name.startswith(("netfclip", "netfcaud")))
    params = [p for p in net.parameters() if p.requires_grad] + [scale]
    print(f"training {sum(p.numel() for p in params[:-1]):,} of {sum(p.numel() for p in net.parameters()):,} "
          f"SyncNet weights ({a.train_only})", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    val = FT.ValSet(val_rows, bank, a.n_val, use_ffmpeg=True)
    ds = FT.FinetuneDataset(train_rows, bank, a.windows_per_clip, a.steps_per_epoch * a.clips_per_batch,
                            a.seed, a.ffmpeg_aug)
    dl = DataLoader(ds, batch_size=a.clips_per_batch, num_workers=a.workers, collate_fn=FT.collate,
                    drop_last=True, persistent_workers=False)

    log_path, last = out / "curves.csv", out / "last.pt"
    start, best, bad = 0, -1.0, 0
    if last.exists():
        ck = torch.load(last, map_location=device)
        net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        with torch.no_grad():
            scale.copy_(ck["scale"])
        start, best, bad = ck["epoch"] + 1, ck["best"], ck["bad"]
        print(f"resumed after epoch {ck['epoch']}, best Val Acc@1f {best:.4f}")
    else:
        v0 = val.score(net, device)
        print("pretrained SyncNet on Val:", json.dumps({k: round(x, 4) for k, x in v0.items()}), flush=True)
        with open(log_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "train_acc31", "scale", "sec", *v0])
            w.writeheader()
            w.writerow({"epoch": -1, "train_loss": "", "train_acc31": "", "scale": float(scale.detach().exp()), "sec": 0, **v0})
        (out / "config.json").write_text(json.dumps({**vars(a), "device": device, "pretrained_val": v0}, indent=2))
        # the pretrained weights are the bar to beat: if no epoch is better, best.pt stays pretrained
        best = v0["val_acc1f"]
        torch.save(net.state_dict(), out / "best.pt")

    step = 0
    for epoch in range(start, a.epochs):
        ds.epoch = epoch
        t0, losses, accs = time.time(), [], []
        for vids, auds, clip_of, cand in dl:
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                v, au = FT.forward_batch(net, vids, auds, device)
            loss, acc = FT.pm_loss(v, au, clip_of.to(device), cand.to(device), scale.exp().clamp(max=100),
                                  in_clip_only=a.negatives == "in-clip")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            losses.append(float(loss)); accs.append(float(acc))
            step += 1
            if step % 50 == 0:
                print(f"epoch {epoch} step {step}: loss {np.mean(losses[-50:]):.3f}  "
                      f"in-clip acc {np.mean(accs[-50:]):.3f}", flush=True)
            if a.max_steps and step >= a.max_steps:
                break
        vres = val.score(net, device)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "train_acc31": float(np.mean(accs)),
               "scale": float(scale.detach().exp()), "sec": time.time() - t0, **vres}
        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=list(row)).writerow(row)
        print(json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in row.items()}), flush=True)
        if vres["val_acc1f"] > best:
            best, bad = vres["val_acc1f"], 0
            torch.save(net.state_dict(), out / "best.pt")
            (out / "best_epoch.txt").write_text(str(epoch))
        else:
            bad += 1
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "scale": scale.detach(), "epoch": epoch, "best": best, "bad": bad}, last)
        if bad >= a.patience or (a.max_steps and step >= a.max_steps):
            break
    print(f"best Val Acc@1f (mean C0-C2) = {best:.4f}; weights: {out / 'best.pt'}")


if __name__ == "__main__":
    main()
