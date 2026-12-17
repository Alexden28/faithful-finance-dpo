"""Keep long GPU jobs gentle on a laptop: wait while it runs on battery or the GPU is too hot."""
from __future__ import annotations

import os
import subprocess
import time

MAX_TEMP, RESUME_TEMP = 80, 75  # °C
POLL = 10  # seconds


def on_battery() -> bool:
    import psutil
    b = psutil.sensors_battery()
    return b is not None and not b.power_plugged


def gpu_temp() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return 0  # no reading: do not block


def wait_until_safe() -> None:
    """Called between generation batches and training steps. FFDPO_NO_GUARD=1 turns it off."""
    if os.environ.get("FFDPO_NO_GUARD"):
        return
    if on_battery():
        print("on battery: waiting for the charger", flush=True)
        while on_battery():
            time.sleep(POLL)
        print("charger back: going on", flush=True)
    if gpu_temp() >= MAX_TEMP:
        for _ in range(30):  # at most five minutes
            time.sleep(POLL)
            if gpu_temp() <= RESUME_TEMP:
                break
