"""Keep media subprocess trees tied to the lifetime of the serving process."""
import os
import shutil
import signal
import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path


def start_media(command, **kwargs):
    # Only the server owns the write end of this pipe. Terminating the server
    # closes it even when the server cannot run its shutdown hooks.
    wrapper = [sys.executable, str(Path(__file__).resolve()), *command]
    return subprocess.Popen(wrapper, stdin=subprocess.PIPE, start_new_session=os.name != "nt", **kwargs)


@contextmanager
def media_process(command, **kwargs):
    with start_media(command, **kwargs) as process:
        lifetime, process.stdin = process.stdin, None
        try:
            yield process
        finally:
            lifetime.close()


def run_media(command, *, timeout=120):
    if shutil.which(command[0]) is None:
        raise FileNotFoundError(command[0])
    with media_process(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
        _, errors = process.communicate(timeout=timeout)
        if process.returncode:
            raise RuntimeError(errors.strip()[-2000:])


def _join_windows_job():
    import ctypes
    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ("process_time", ctypes.c_longlong), ("job_time", ctypes.c_longlong),
            ("flags", wintypes.DWORD), ("min_working_set", ctypes.c_size_t),
            ("max_working_set", ctypes.c_size_t), ("active_processes", wintypes.DWORD),
            ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD),
        ]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [("basic", BasicLimits), ("io_counters", ctypes.c_ulonglong * 6),
                    ("memory_limits", ctypes.c_size_t * 4)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    limits = ExtendedLimits()
    limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not (kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            and kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess())):
        error = ctypes.get_last_error()
        kernel.CloseHandle(job)
        raise ctypes.WinError(error)
    # Windows closes the non-inheritable job handle when this supervisor exits.


def _supervise(command):
    if os.name == "nt":
        _join_windows_job()

    def stop_on_parent_exit():
        os.read(sys.stdin.fileno(), 1)
        if os.name == "nt":
            os._exit(1)
        os.killpg(os.getpgrp(), signal.SIGKILL)

    threading.Thread(target=stop_on_parent_exit, daemon=True).start()
    return subprocess.call(command, stdin=subprocess.DEVNULL)


if __name__ == "__main__":
    sys.exit(_supervise(sys.argv[1:]))
