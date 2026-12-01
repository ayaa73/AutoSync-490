"""Train the M1 match-and-offset head on cached SyncNet embeddings (plan v6, section 04).

The code follows the course's supervised training process (EECE 490, "SML training process"):
  1 prepare the training dataset   -> HeadDataset (train split only) + a fixed Val set
  2 initialise the algorithm       -> MatchOffsetHead with random weights, AdamW, lr schedule
  3 loop over the training data    -> epochs x mini-batches of 64 examples
  4 make a prediction              -> offset logits (31 classes) + match logit
  5 calculate the prediction error -> loss = cross-entropy (offset) + binary cross-entropy (match)
  6 update the parameters          -> backpropagation + AdamW step; Val decides early stopping

Rules from the plan built in:
- fitted on the train split only; Val only selects the checkpoint and stops training
- selection metric: Val Acc@1f in VID mode averaged over C0, C1, C2 (fixed val examples)
- AdamW lr 3e-4, weight decay 0.01, 1 epoch warm-up then cosine, dropout 0.2
- early stopping patience 5, at most 40 epochs; best checkpoint kept
- a checkpoint with optimiser state every epoch, so a Colab disconnect can resume

Example:
  python scripts/train_head.py --train /content/packed/train --val /content/packed/val \
      --out /content/drive/MyDrive/autosync/checkpoints/m1_seed0 --seed 0
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync import constants as C  # noqa: E402
from autosync.data.sampler import ExampleSpec, MixConfig  # noqa: E402
from autosync.models.head import MatchOffsetHead, count_parameters, make_head, distill_loss, head_from_checkpoint, head_loss  # noqa: E402
from autosync.train.head_data import HeadDataset, PackedSplit, collate, make_example  # noqa: E402


def fixed_val_set(packed_dir, n_per_level, seed=12345):
    """Fixed VID-mode validation examples: per level, n shifted (|k| <= 15) examples
    plus wrong-audio negatives, drawn once with a fixed seed."""
    ps = PackedSplit(packed_dir)
    rng = np.random.default_rng(seed)
    out = {}
    for lvl in C.LEVELS:
        items = []
        for _ in range(n_per_level):
            i = int(rng.choice(ps.clips))
            if rng.random() < 0.75:
                k = int(rng.integers(-C.K_MAX, C.K_MAX + 1))
                spec = ExampleSpec("shifted", k, 1, k + C.K_MAX, None, lvl, "VID")
            else:
                spec = ExampleSpec("wrong_audio", 0, 0, -1, str(rng.choice(["other_speaker", "same_speaker"])), lvl, "VID")
            x, m, c, y, _ = make_example(ps, i, spec, rng)
            items.append((x, m, c, y))
        out[lvl] = items
    return out


@torch.no_grad()
def evaluate(model, val, device):
    model.eval()
    res = {}
    for lvl, items in val.items():
        x, m, c, y = collate(items)
        off, mt = model(x.to(device), m.to(device))
        pred = off.argmax(1).cpu()
        pos = c >= 0
        acc1 = float(((pred[pos] - c[pos]).abs() <= C.TOL_PRIMARY_FRAMES).float().mean())
        top1 = float((pred[pos] == c[pos]).float().mean())
        p = torch.sigmoid(mt).cpu()
        match_acc = float(((p > 0.5).long() == y).float().mean())
        loss, _ = head_loss(off.cpu(), mt.cpu(), c, y)
        res[lvl] = {"acc1f": acc1, "top1": top1, "match_acc": match_acc, "loss": float(loss)}
    res["selection"] = float(np.mean([res[l]["acc1f"] for l in C.LEVELS]))
    res["loss"] = float(np.mean([res[l]["loss"] for l in C.LEVELS]))
    return res


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent).stdout.strip() or "no-git"
    except Exception:
        return "no-git"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--n-per-epoch", type=int, default=50000)
    ap.add_argument("--n-val-per-level", type=int, default=1500)
    ap.add_argument("--p-near", type=float, default=0.25, help="hard near-offset share; 0 = plan's uniform k")
    ap.add_argument("--p-same-speaker", type=float, default=0.4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-strong-aug", action="store_true",
                    help="ablation: train only on version 0 of each level (no random lighting/blur/codec/mic chain)")
    ap.add_argument("--level-probs", help="(22 Nov) how often each level C0,C1,C2 is practised, e.g. 0.25,0.25,0.5 "
                    "(hard-example oversampling); default: equally often")
    ap.add_argument("--hidden", type=int, default=128, help="(24 Nov) width of the head; 64 = ~33k parameters")
    ap.add_argument("--arch", choices=["cnn", "transformer"], default="cnn",
                    help="(24 Nov, 20t) cnn = the plan's head; transformer = self-attention over the whole window")
    ap.add_argument("--layers", type=int, default=2, help="transformer layers (--arch transformer)")
    ap.add_argument("--heads", type=int, default=4, help="attention heads per layer (--arch transformer)")
    ap.add_argument("--teacher", help="(24 Nov, 20j) best.pt of a trained head: knowledge distillation into this one")
    ap.add_argument("--distill-alpha", type=float, default=0.5, help="share of the distillation loss (rest: true labels)")
    ap.add_argument("--distill-t", type=float, default=2.0, help="distillation temperature")
    ap.add_argument("--focal-gamma", type=float, default=0.0, help="(24 Nov, 20k) focal loss on the offset classes; 0 = plain CE")
    ap.add_argument("--curriculum", type=int, default=0,
                    help="(24 Nov, 20k) curriculum learning: for this many epochs the levels are introduced easy -> hard "
                         "(first third C0 only, second third C0+C1, then all levels); 0 = off")
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop after this many steps")
    ap.add_argument("--allow-cpu", action="store_true", help="train without a GPU (much slower)")
    args = ap.parse_args()
    if not torch.cuda.is_available() and not (args.allow_cpu or args.max_steps):
        sys.exit("NO GPU (device cpu): Runtime -> Change runtime type -> T4 GPU (or L4) -> Save, then START HERE and this cell again.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # ---- 1. prepare the training dataset (labels are generated: known shift k*, match yes/no)
    print("1/6 preparing the training dataset", flush=True)
    ps_other = (1 - args.p_same_speaker) * (2 / 3)
    mix = MixConfig(p_near=args.p_near,
                    wrong_audio_probs=(ps_other, args.p_same_speaker, 1 - args.p_same_speaker - ps_other),
                    level_probs=tuple(float(x) for x in args.level_probs.split(",")) if args.level_probs else None)
    if args.level_probs:
        print(f"    levels practised with probabilities {dict(zip(mix.levels, mix.level_probs))}", flush=True)
    ds = HeadDataset(args.train, args.n_per_epoch, mix, seed=args.seed, max_versions=1 if args.no_strong_aug else 0)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                    collate_fn=collate, drop_last=True, persistent_workers=False)
    val = fixed_val_set(args.val, args.n_val_per_level)

    # ---- 2. initialise the algorithm: random weights, optimiser, learning-rate schedule
    print("2/6 initialising the model (random weights) and the AdamW optimiser", flush=True)
    model = make_head(args.arch, args.hidden, args.layers, args.heads).to(device)
    if args.arch != "cnn":
        print(f"    head architecture: {args.arch} ({args.layers} layers, {args.heads} attention heads)", flush=True)
    teacher = None
    if args.teacher:
        teacher = head_from_checkpoint(torch.load(args.teacher, map_location=device), device).eval()
        for p_ in teacher.parameters():
            p_.requires_grad_(False)
        print(f"    knowledge distillation from {args.teacher} ({sum(p.numel() for p in teacher.parameters())} "
              f"parameters) into a head of width {args.hidden}, alpha {args.distill_alpha}, T {args.distill_t}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = len(dl)
    total = steps_per_epoch * args.epochs
    warm = steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    config = {**vars(args), "commit": git_commit(), "n_params": count_parameters(model), "device": device,
              "mix": mix.__dict__ if hasattr(mix, "__dict__") else str(mix)}
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str))
    print(f"head parameters: {config['n_params']}  device: {device}  steps/epoch: {steps_per_epoch}")

    start_epoch, best, bad = 0, -1.0, 0
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best, bad = ck["epoch"] + 1, ck["best"], ck["bad"]
        print(f"resumed from epoch {ck['epoch']}, best {best:.4f}")

    log_path = out / "curves.csv"
    new_log = not log_path.exists()
    step = 0
    print("3-6/6 training: loop over the data -> predict -> error (loss) -> update the weights", flush=True)
    # ---- 3. loop over the data points (epochs x mini-batches)
    from dataclasses import replace as _replace
    base_mix = ds.mix
    for epoch in range(start_epoch, args.epochs):
        ds.epoch = epoch
        if args.curriculum:
            third = max(1, args.curriculum // 3)
            stage = (C.LEVELS[:1] if epoch < third else C.LEVELS[:2] if epoch < 2 * third else
                     C.LEVELS if epoch < args.curriculum else None)
            if stage is None or len(stage) == len(C.LEVELS):
                ds.mix = base_mix
            else:
                ds.mix = _replace(base_mix, level_probs=tuple(1 / len(stage) if l in stage else 0.0 for l in base_mix.levels))
            print(f"    curriculum epoch {epoch}: levels {stage or C.LEVELS}", flush=True)
        model.train()
        t0, tl, tn, tacc = time.time(), 0.0, 0, []
        for x, m, c, y in dl:
            x, m, c, y = x.to(device), m.to(device), c.to(device), y.to(device)
            # ---- 4. make a prediction
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                off, mt = model(x, m)
            # ---- 5. calculate the prediction error (predicted vs actual offset and match)
            loss, _ = head_loss(off.float(), mt.float(), c, y, focal_gamma=args.focal_gamma)
            if teacher is not None:
                with torch.no_grad():
                    t_off, t_mt = teacher(x, m)
                loss = (1 - args.distill_alpha) * loss + args.distill_alpha * distill_loss(
                    off.float(), mt.float(), t_off.float(), t_mt.float(), c, args.distill_t)
            # ---- 6. update the parameters (backpropagation + AdamW step)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(y); tn += len(y)
            pos = c >= 0
            if pos.any():
                tacc.append(float(((off.argmax(1)[pos] - c[pos]).abs() <= 1).float().mean()))
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
        v = evaluate(model, val, device)
        row = {"epoch": epoch, "train_loss": tl / max(1, tn), "train_acc1f": float(np.mean(tacc)) if tacc else 0,
               "val_loss": v["loss"], "val_sel_acc1f_vid": v["selection"],
               **{f"val_{l}_{k}": v[l][k] for l in C.LEVELS for k in ("acc1f", "top1", "match_acc")},
               "lr": sched.get_last_lr()[0], "sec": time.time() - t0}
        with open(log_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new_log:
                w.writeheader(); new_log = False
            w.writerow(row)
        print(json.dumps({k: (round(v_, 4) if isinstance(v_, float) else v_) for k, v_ in row.items()}))
        if v["selection"] > best:
            best, bad = v["selection"], 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": v, "config": config}, out / "best.pt")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "bad": bad}, last)
        if args.curriculum and epoch < args.curriculum:
            bad = 0                              # no early stop before every level has been introduced
        if bad >= args.patience or (args.max_steps and step >= args.max_steps):
            print(f"stopping at epoch {epoch}; best Val Acc@1f (VID, mean C0-C2) = {best:.4f}")
            break


if __name__ == "__main__":
    main()
