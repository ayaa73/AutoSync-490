"""Single source of truth for every timing number in AutoSync (plan v6, section 01).

Sign convention
---------------
tau (seconds) is the time in the recorder audio file that lines up with the
first video frame. At video time t the matching recorder audio is at tau + t.
tau < 0 means the recorder started |tau| seconds after the camera.
Error e = tau_hat - tau. e > 0 means the audio plays content from too late,
so it leads the picture.

In window units an offset index delta means: audio window t + delta is paired
with video window t. So delta (frames) = tau / FRAME_S.
"""

FPS = 25                      # video is converted to 25 fps CFR
FRAME_S = 1.0 / FPS           # 40 ms per video frame
FRAME_MS = 40
SR = 16000                    # model audio: 16 kHz mono
SAMPLES_PER_FRAME = SR // FPS  # 640

# SyncNet MFCC timing: 25 ms window, 10 ms step, no centring
MFCC_WIN_S = 0.025
MFCC_HOP_S = 0.010
MFCC_PER_FRAME = 4            # 4 MFCC frames per video frame
N_MFCC = 13

# SyncNet windows: 5 video frames <-> 20 MFCC frames (0.2 s)
VIDEO_WIN_FRAMES = 5
AUDIO_WIN_MFCC = 20

# Offset head: 31 classes, k = -15..+15 frames around a coarse candidate
K_MAX = 15
N_OFFSET_CLASSES = 2 * K_MAX + 1  # 31; class c = k + 15, class 15 = candidate exactly right
N_HEAD_CHANNELS = N_OFFSET_CLASSES + 2  # 31 similarity + face conf + recorder VAD = 33
N_CANDIDATES = 5              # coarse candidates per audio file
FUSE_W = 2.0                  # fused candidate rule: match logit - FUSE_W x normalised SyncNet distance
                              # (chosen on Val 30 Oct with scripts/tune_rules.py; confirmed on Calib)
FUSE_KEEP_B_FRAMES = 2        # keep SyncNet (b)'s sub-frame offset when the fused pick agrees within this

MIN_OVERLAP_S = 2.0           # every candidate needs >= 2 s of overlap
MIN_OVERLAP_FRAMES = int(round(MIN_OVERLAP_S * FPS))  # 50
MIN_DURATION_S = 2.0          # shorter inputs are invalid_input

# Synthetic recorder offsets
TAU_MIN_S = -10.0
TAU_MAX_S = 20.0

# Tolerances
TOL_PRIMARY_FRAMES = 1        # Acc@1f, |e| <= 40 ms
TOL_SECONDARY_FRAMES = 2      # Acc@2f, |e| <= 80 ms
EBU_R37_MS = (-60.0, 40.0)    # e in [-60, +40] ms, positive = audio leads

# SyncNet crop (run_pipeline.crop_video): half-size bs = max box side / 2, crop width
# 2 * bs * (1 + crop_scale) with crop_scale 0.4, so the face is 1 / 1.4 of the 224 px crop.
SYNCNET_CROP = 224
SYNCNET_CROP_SCALE = 0.40
FACE_FRACTION_OF_CROP = 1.0 / (1.0 + SYNCNET_CROP_SCALE)

LEVELS = ("C0", "C1", "C2")
MODES = ("CAM", "VID")
SPLITS = ("train", "val", "calib", "test")


def seconds_to_frames(t_s: float) -> float:
    return t_s / FRAME_S


def frames_to_seconds(frames: float) -> float:
    return frames * FRAME_S


def seconds_to_samples(t_s: float, sr: int = SR) -> int:
    return int(round(t_s * sr))


def n_video_windows(n_frames: int) -> int:
    """Video window t covers frames t..t+4."""
    return max(0, n_frames - VIDEO_WIN_FRAMES + 1)


def n_mfcc_frames(n_samples: int, sr: int = SR) -> int:
    """Uncentred framing, as python_speech_features does: 1 + ceil((N - win) / hop)."""
    win = int(round(MFCC_WIN_S * sr))
    hop = int(round(MFCC_HOP_S * sr))
    if n_samples < win:
        return 0
    return 1 + -(-(n_samples - win) // hop)


def n_audio_windows(n_mfcc: int) -> int:
    """Audio window t covers MFCC frames 4t..4t+19."""
    if n_mfcc < AUDIO_WIN_MFCC:
        return 0
    return (n_mfcc - AUDIO_WIN_MFCC) // MFCC_PER_FRAME + 1
