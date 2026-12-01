"""(21 Nov) Check the sound cleaner BEFORE using it: does it run, does it keep the timing, does it help?

On a few Val clips (clean GRID audio):
  1. delay: the cleaner's own delay is measured on clean speech and corrected. Checked twice: (a) cleaned CLEAN
     speech must line up with itself within 1 ms (16 samples); (b) for damaged audio, the cleaned audio is compared
     with the DAMAGED INPUT it was given (not with the clean speech: a far microphone and room echo already move
     that comparison before any cleaning; fixed 21 Nov after the first run). A sync tool cannot accept a shift.
  2. help: SI-SDR (how close the audio is to the clean speech, dB) of the noisy clip and of the cleaned clip,
     for the 19z "loud noise" damage (F_noise) and "room echo" damage (F_echo). Positive gain = it cleans.
Prints PASS or FAIL. Takes a few minutes.

  python scripts/enhance_check.py --pre .../preprocessed.csv --musan ... --rirs ... --method dfn
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autosync import constants as C  # noqa: E402
from autosync.augment.audio import NoiseBank  # noqa: E402
from autosync.augment.enhance import METHODS, SpeechEnhancer, estimate_lag, si_sdr  # noqa: E402
from autosync.data import conditions as CO  # noqa: E402
from autosync.data.rows import read_pre  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre", required=True, nargs="+")
    ap.add_argument("--musan")
    ap.add_argument("--rirs")
    ap.add_argument("--method", default="dfn", choices=[m for m in METHODS if m != "none"])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import soundfile as sf

    rows = sorted((r for r in read_pre(a.pre) if r.get("status") == "ok" and r["split"] == "val"),
                  key=lambda r: r["source_id"])
    if len(rows) < 3:
        sys.exit("need at least 3 Val clips")
    rng = np.random.default_rng(a.seed)
    pick = [rows[i] for i in rng.choice(len(rows), size=min(a.n + 3, len(rows)), replace=False)]
    clips = [sf.read(r["audio_path"], dtype="float32")[0] for r in pick]
    bank = NoiseBank.from_dirs(a.musan, a.rirs, seed=a.seed)
    bank.speech = clips[a.n:]                     # babble from other Val clips, never the tested clip itself
    clips = clips[:a.n]

    print(f"loading the sound cleaner: {a.method}", flush=True)
    enh = SpeechEnhancer(a.method)
    lag = enh.calibrate(np.concatenate(clips[:3]))
    print(f"built-in delay: {lag} samples ({lag / C.SR * 1000:.2f} ms), corrected from now on", flush=True)

    clean_lags = [abs(estimate_lag(c, enh(c))) for c in clips]
    print(f"(a) cleaned clean speech vs itself, delay per clip (samples): {clean_lags}")
    rel, gains = [], {"F_noise": [], "F_echo": []}
    print(f"\n{'clip':>4s} {'damage':8s} {'SI-SDR noisy':>13s} {'cleaned':>8s} {'gain':>6s} {'delay vs input':>15s}")
    for k, clean in enumerate(clips):
        for lvl in ("F_noise", "F_echo"):
            noisy, p = CO.degrade_audio(clean, lvl, rng, bank, use_codec=False)
            out = enh(noisy)
            d = estimate_lag(noisy, out)                 # (b) cleaned vs the damaged input it was given
            rel.append(abs(d))
            g0, g1 = si_sdr(clean, noisy), si_sdr(clean, out)
            gains[lvl].append(g1 - g0)
            print(f"{k:4d} {lvl:8s} {g0:13.1f} {g1:8.1f} {g1 - g0:+6.1f} {d:12d} smp", flush=True)
    print()
    for lvl, g in gains.items():
        print(f"mean SI-SDR gain, {lvl}: {np.mean(g):+.1f} dB")
    worst_clean, med_rel = max(clean_lags), float(np.median(rel))
    ok_delay = worst_clean <= 16 and med_rel <= 16
    ok_help = np.mean(gains["F_noise"]) > 0
    print(f"(a) largest delay on clean speech: {worst_clean} samples; (b) median delay vs the damaged input: "
          f"{med_rel:.0f} samples -> {'OK' if ok_delay else 'TOO LARGE (the cleaner shifts the sound)'}")
    print("PASS: use this cleaner in 20e-2 and 20e-3" if ok_delay and ok_help else
          "FAIL: do not use this cleaner; send Claude a screenshot")


if __name__ == "__main__":
    main()
