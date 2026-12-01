"""The final AutoSync decision for one video + one audio file (plan v6, section 05: routing).

Inputs are already-scored candidates; this module holds only the decision rules, so they can be
tested without SyncNet or a GPU. scripts/autosync_sync.py does the file work around it.

Routing (agreed case table, 30 Oct):
  camera has sound      -> audio-to-audio (GCC-PHAT) if its calibrated confidence passes its threshold
  faces visible         -> every face track is scored by the face model (M1) on its own; tracks that
                           don't match (not the speaker, or another person) drop out; the most confident
                           matching track gives the offset
  several matching faces that disagree by more than 2 frames -> review (they share one recording,
                           so a real sync gives the same offset for all of them)
  GCC and the face model both confident but disagreeing -> review (GCC is over-confident at C2)
  no face matches clearly: no_match only if every face is clearly below the no-match threshold
                           (theta_nomatch), else review with the best guess
  no usable face and no confident camera sound -> review (no_face) or no_match
Offsets: tau_s = time in the audio file that lines up with the FIRST frame of the whole video
(constants.py convention). A face track starting at video frame f0 has tau_track - f0 x 40 ms.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from . import constants as C

AGREE_FRAMES = 2


@dataclass
class TrackResult:
    track: int
    first_frame: int
    n_frames: int
    tau_s: float               # in whole-video time (already shifted by first_frame)
    confidence: float          # calibrated P(right file and |e| <= 1 frame)
    match_p: float             # calibrated P(right file)
    auto: bool                 # confidence >= theta
    match: bool                # match_p >= theta_match
    no_match: Optional[bool] = None   # match_p < theta_nomatch: clearly not this audio (None: = not match)

    @property
    def clearly_no(self) -> bool:
        return (not self.match) if self.no_match is None else self.no_match


@dataclass
class GccResult:
    tau_s: float
    psr: float
    confidence: float
    auto: bool


@dataclass
class Decision:
    match: str                 # "yes" | "no" | "unsure"
    status: str                # "auto" (synced file written) | "review" | "no_match"
    offset_s: Optional[float]
    confidence: float
    method: str                # "audio-to-audio (GCC-PHAT)" | "face model (track k)" | "none"
    reason: str
    tracks: List[Dict] = field(default_factory=list)
    gcc: Optional[Dict] = None

    def to_dict(self):
        return asdict(self)


def _close(a: float, b: float, frames: int = AGREE_FRAMES) -> bool:
    return abs(a - b) <= frames * C.FRAME_S + 1e-6


def decide(tracks: List[TrackResult], gcc: Optional[GccResult]) -> Decision:
    T = [asdict(t) for t in tracks]
    G = asdict(gcc) if gcc else None
    matching = sorted([t for t in tracks if t.match], key=lambda t: -t.confidence)
    best = matching[0] if matching else None
    # 1. several confident faces must agree
    if best is not None:
        clash = [t for t in matching[1:] if t.auto and not _close(t.tau_s, best.tau_s)]
        if best.auto and clash:
            return Decision("unsure", "review", best.tau_s, best.confidence, f"face model (track {best.track})",
                            f"{len(clash) + 1} faces match the audio but give different offsets "
                            f"({best.tau_s:+.2f} s vs {clash[0].tau_s:+.2f} s)", T, G)
    # 2. camera sound (audio-to-audio) when it is confident
    if gcc is not None and gcc.auto:
        if best is not None and best.auto and not _close(gcc.tau_s, best.tau_s):
            return Decision("unsure", "review", gcc.tau_s, max(gcc.confidence, best.confidence),
                            "audio-to-audio (GCC-PHAT)",
                            f"camera sound says {gcc.tau_s:+.2f} s but the face says {best.tau_s:+.2f} s", T, G)
        return Decision("yes", "auto", gcc.tau_s, gcc.confidence, "audio-to-audio (GCC-PHAT)",
                        "the camera's own sound matches the audio file", T, G)
    # 3. the face model
    if best is not None:
        if best.auto:
            return Decision("yes", "auto", best.tau_s, best.confidence, f"face model (track {best.track})",
                            "the lips match the audio with high confidence", T, G)
        return Decision("unsure", "review", best.tau_s, best.confidence, f"face model (track {best.track})",
                        "the lips probably match, but the offset is not certain enough to sync automatically",
                        T, G)
    if tracks:
        top = max(tracks, key=lambda t: t.match_p)
        if all(t.clearly_no for t in tracks):
            return Decision("no", "no_match", None, top.confidence, "face model",
                            f"no face in the video matches this audio (best match probability {top.match_p:.2f})", T, G)
        # between the two thresholds: neither a clear match nor a clear mismatch (14 Nov: real phone
        # videos score lower than GRID, and a confident "no match" there was wrong) -> a person checks
        return Decision("unsure", "review", top.tau_s, top.confidence, f"face model (track {top.track})",
                        f"a face may match this audio (match probability {top.match_p:.2f}), but not clearly "
                        f"enough: check by hand, best guess {top.tau_s:+.2f} s", T, G)
    if gcc is not None:
        return Decision("unsure", "review", gcc.tau_s, gcc.confidence, "audio-to-audio (GCC-PHAT)",
                        "no usable face, and the camera sound is not a confident match", T, G)
    return Decision("unsure", "review", None, 0.0, "none",
                    "no usable face and no camera sound: AutoSync cannot judge this video", T, G)
