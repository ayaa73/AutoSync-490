"""Difficulty levels C0/C1/C2 and input modes CAM/VID (plan v6, section 01).

These are the *evaluation* conditions: fixed definitions applied identically to
every method. (Training uses the broader random chains in augment/.)

Recorder track: always clean audio + mild lavalier EQ (+-3 dB high shelf) + a 40 dB
noise floor, so in CAM mode the two tracks are never identical.
CAM: the level's degradation goes on the camera audio; the recorder stays as above.
VID: there is no camera audio; the level's degradation goes on the recorder audio.

Every builder returns the parameters it drew, for the manifest's params column.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from .. import constants as C
from ..augment import audio as A
from ..augment import video as V

AUDIO_LEVELS = {
    "C0": dict(rt60=(0.1, 0.3), dist=(1.0, 2.0), noise=("noise",), snr=(25.0, 30.0), gain=3.0,
               bandpass=(120.0, 7000.0), mp3_kbps=None),
    "C1": dict(rt60=(0.3, 0.6), dist=(1.0, 3.0), noise=("noise", "babble", "music"), snr=(10.0, 20.0), gain=6.0,
               bandpass=None, mp3_kbps=None),
    "C2": dict(rt60=(0.6, 1.0), dist=(3.0, 6.0), noise=("noise", "babble", "music"), snr=(-5.0, 5.0), gain=10.0,
               bandpass=None, mp3_kbps=32),
}

VIDEO_LEVELS = {
    "C0": dict(crf=None, face_px=None, occlude=0.0),
    "C1": dict(crf=28, face_px=(80.0, 120.0), occlude=0.0),
    "C2": dict(crf=35, face_px=(40.0, 60.0), occlude=0.30),
}


# (19 Nov) ONE-DAMAGE levels for the step-19z diagnosis: C0 everywhere except ONE factor set to its C2 value, so a
# table over these names shows which single damage costs the most (the outside evaluation: "C2 mixes everything").
# Kept apart from AUDIO_LEVELS / VIDEO_LEVELS so C0/C1/C2 and every earlier table stay exactly as they were.
_A0, _V0 = AUDIO_LEVELS["C0"], VIDEO_LEVELS["C0"]
FACTOR_LEVELS = {
    "F_noise": ({**_A0, "noise": AUDIO_LEVELS["C2"]["noise"], "snr": AUDIO_LEVELS["C2"]["snr"]}, _V0),
    "F_echo":  ({**_A0, "rt60": AUDIO_LEVELS["C2"]["rt60"], "dist": AUDIO_LEVELS["C2"]["dist"]}, _V0),
    "F_codec": ({**_A0, "mp3_kbps": AUDIO_LEVELS["C2"]["mp3_kbps"]}, _V0),
    "F_face":  (_A0, {**_V0, "face_px": VIDEO_LEVELS["C2"]["face_px"]}),
    "F_crf":   (_A0, {**_V0, "crf": VIDEO_LEVELS["C2"]["crf"]}),
    "F_occ":   (_A0, {**_V0, "occlude": VIDEO_LEVELS["C2"]["occlude"]}),
    # (21 Nov) all three C2 VIDEO damages together, clean (C0) audio: the best a perfect sound cleaner could reach at C2
    "F_video": (_A0, VIDEO_LEVELS["C2"]),
}


def _audio_level(level: str) -> Dict:
    return FACTOR_LEVELS[level][0] if level in FACTOR_LEVELS else AUDIO_LEVELS[level]


def _video_level(level: str) -> Dict:
    return FACTOR_LEVELS[level][1] if level in FACTOR_LEVELS else VIDEO_LEVELS[level]


def recorder_base(clean: np.ndarray, rng: np.random.Generator, bank: A.NoiseBank) -> Tuple[np.ndarray, Dict]:
    p = {"lav_shelf_db": float(rng.uniform(-3, 3)), "noise_floor_db": 40.0}
    y = A.high_shelf(clean, p["lav_shelf_db"])
    y = A.add_noise_snr(y, bank.get("noise", rng, len(y)), 40.0, rng)
    return y, p


def degrade_audio(x: np.ndarray, level: str, rng: np.random.Generator, bank: A.NoiseBank,
                  use_codec: bool = True) -> Tuple[np.ndarray, Dict]:
    """Apply one level's audio degradation (room, mic distance, noise, gain, codec)."""
    L = _audio_level(level)
    p: Dict[str, object] = {"level": level}
    p["rt60"], p["dist"] = float(rng.uniform(*L["rt60"])), float(rng.uniform(*L["dist"]))
    # synthetic RIR so RT60 and distance are exactly the level's values
    y = A.apply_rir(x, A.synthetic_rir(rng, p["rt60"], p["dist"]))
    if L["bandpass"]:
        p["bandpass"] = L["bandpass"]
        y = A.bandpass(y, *L["bandpass"])
    p["noise"] = str(rng.choice(L["noise"]))
    p["snr"] = float(rng.uniform(*L["snr"]))
    y = A.add_noise_snr(y, bank.get(p["noise"], rng, len(y)), p["snr"], rng)
    p["gain"] = float(rng.uniform(-L["gain"], L["gain"]))
    y = A.gain_db(y, p["gain"])
    if L["mp3_kbps"] and use_codec:
        p["mp3_kbps"] = L["mp3_kbps"]
        y = A.codec_roundtrip(y, "mp3", L["mp3_kbps"])
    return y, p


def build_audio_condition(clean: np.ndarray, mode: str, level: str, rng: np.random.Generator,
                          bank: A.NoiseBank, use_codec: bool = True):
    """Returns (camera_audio or None, recorder_audio, params). Both are time-aligned
    with `clean`; place the recorder audio at tau afterwards with shifts.make_recorder."""
    if mode not in C.MODES or level not in C.LEVELS:
        raise ValueError(f"unknown mode/level {mode}/{level}")
    rec, p_rec = recorder_base(clean, rng, bank)
    params = {"mode": mode, "level": level, "recorder_base": p_rec}
    if mode == "CAM":
        cam, p = degrade_audio(clean, level, rng, bank, use_codec)
        params["camera"] = p
        return cam, rec, params
    rec, p = degrade_audio(rec, level, rng, bank, use_codec)
    params["recorder"] = p
    return None, rec, params


def build_video_condition(frames: np.ndarray, level: str, rng: np.random.Generator,
                          use_ffmpeg: bool = True):
    """Returns (frames, params, occluded-frame mask)."""
    L = _video_level(level)
    p: Dict[str, object] = {"level": level}
    y = frames
    occ = np.zeros(len(frames), bool)
    if L["face_px"]:
        p["face_px"] = float(rng.uniform(*L["face_px"]))
        y = V.downscale_face(y, p["face_px"])
    if L["occlude"]:
        p["occlude"] = L["occlude"]
        y, occ = V.occlude(y, rng, L["occlude"])
    if L["crf"] and use_ffmpeg:
        p["crf"] = L["crf"]
        y = V.h264_roundtrip(y, L["crf"])
    return y, p, occ
