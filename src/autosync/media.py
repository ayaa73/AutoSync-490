"""ffmpeg helpers shared by the final tool (scripts/autosync_sync.py) and the web API (serving/app.py).

Offset convention (constants.py): tau_s = the time in the audio file that lines up with the FIRST video frame.
  tau_s > 0  the audio file started recording earlier than the video: its first tau_s seconds are cut
  tau_s < 0  the audio file started later: -tau_s seconds of silence are put before it
"""
from __future__ import annotations

import subprocess
from pathlib import Path

MAX_SHIFT_S = 600.0          # a hand-set offset (the +/- buttons) is refused beyond 10 minutes


def run(cmd, **kw):
    p = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if p.returncode:
        raise RuntimeError(f"command failed: {' '.join(map(str, cmd))}\n{p.stderr[-2000:]}")
    return p


def audio_filter(tau_s: float) -> str:
    """The ffmpeg audio filter that puts audio-file time tau_s under the first video frame."""
    if tau_s >= 0:
        return f"atrim=start={tau_s:.4f},asetpts=PTS-STARTPTS,apad"
    return f"adelay={int(round(-tau_s * 1000))}:all=1,apad"


def shift_and_mux(video, audio, tau_s: float, dst, *, runner=run):
    """Original video picture + the audio file moved by tau_s (any audio format ffmpeg reads)."""
    base = ["ffmpeg", "-y", "-v", "error", "-i", str(video), "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0",
            "-af", audio_filter(tau_s), "-shortest", "-c:a", "aac", "-b:a", "192k"]
    try:
        runner(base + ["-c:v", "copy", str(dst)])
    except RuntimeError:                      # video codec not allowed in mp4: re-encode
        runner(base + ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", str(dst)])
    return Path(dst)


def browser_audio(src, dst, *, runner=run):
    """A copy of the audio file every browser can play (AAC in .m4a), for the live +/- preview."""
    runner(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-c:a", "aac", "-b:a", "128k", str(dst)])
    return Path(dst)
