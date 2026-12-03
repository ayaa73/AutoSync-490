"""Lifecycle checks for the supervisor used by the web worker."""
import shutil
import subprocess
import sys
import time

import pytest

from autosync.serving.process import media_process


def test_media_process_preserves_output_and_exit_status():
    command = [sys.executable, "-c", "print('child output', flush=True); raise SystemExit(7)"]
    with media_process(command, stdout=subprocess.PIPE, text=True) as child:
        assert child.stdout.read().strip() == "child output"
        assert child.wait(timeout=10) == 7


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required")
def test_killed_worker_terminates_ffmpeg_grandchild():
    psutil = pytest.importorskip("psutil")
    worker_code = """
import sys
from autosync.serving.process import media_process

estimator = "import subprocess, sys; subprocess.check_call(sys.argv[1:])"
ffmpeg = ["ffmpeg", "-v", "error", "-re", "-f", "lavfi", "-i", "anullsrc",
          "-t", "60", "-f", "null", "-"]
with media_process([sys.executable, "-c", estimator, *ffmpeg]) as process:
    process.wait()
"""
    with subprocess.Popen([sys.executable, "-c", worker_code]) as worker:
        owner = psutil.Process(worker.pid)
        ffmpeg = None
        try:
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline and ffmpeg is None and worker.poll() is None:
                ffmpeg = next((child for child in owner.children(recursive=True)
                               if child.name().lower() in ("ffmpeg", "ffmpeg.exe")), None)
                if ffmpeg is None:
                    time.sleep(0.05)
            assert ffmpeg is not None, "the test did not start FFmpeg"
            worker.kill()
            worker.wait(timeout=10)
            deadline = time.monotonic() + 10
            while ffmpeg.is_running() and time.monotonic() < deadline:
                try:
                    if ffmpeg.status() == psutil.STATUS_ZOMBIE:
                        break
                except psutil.NoSuchProcess:
                    break
                time.sleep(0.05)
            else:
                assert not ffmpeg.is_running(), "FFmpeg survived a killed worker"
        finally:
            if worker.poll() is None:
                worker.kill()
            if ffmpeg is not None and ffmpeg.is_running():
                try:
                    ffmpeg.kill()
                except psutil.NoSuchProcess:
                    pass
