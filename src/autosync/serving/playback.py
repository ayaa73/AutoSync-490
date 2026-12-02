"""FFmpeg operations for browser preview and final MP4 export."""
from pathlib import Path

from autosync.media import audio_filter
from autosync.serving.process import run_media


def preview_audio(source: str, destination: Path) -> None:
    run_media(["ffmpeg", "-y", "-v", "error", "-i", source, "-vn", "-c:a", "aac", "-b:a", "128k",
         "-movflags", "+faststart",
         str(destination)], timeout=90)


def preview_video(source: Path, destination: Path) -> None:
    run_media(["ffmpeg", "-y", "-v", "error", "-i", str(source), "-map", "0:v:0", "-an",
         "-c:v", "copy", "-movflags", "+faststart", str(destination)], timeout=60)


def export_video(video: str, audio: str, offset: float, video_duration: float,
                 audio_duration: float, destination: Path) -> None:
    command = ["ffmpeg", "-y", "-v", "error", "-i", video]
    if offset >= audio_duration:
        # Trimming past the last sample leaves no input to pad, so mux silence explicitly.
        command += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
    else:
        command += ["-i", audio, "-af", audio_filter(offset)]
    # Bound padding explicitly. Some FFmpeg builds do not stop an infinite pad with stream copy.
    command += ["-map", "0:v:0", "-map", "1:a:0", "-t", str(video_duration), "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(destination)]
    run_media(command, timeout=120)
