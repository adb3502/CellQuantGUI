"""Child process for the GPU-queue tests: hold the GPU slot, then exit.

Usage: python gpu_holder_child.py <login> <hold_seconds>
Prints "ready" once the slot is held so the parent knows when to start.
The data dir comes from CELLQUANT_DATA_DIR, as in a real engine.
"""
import sys
import time

from cellquant.core.gpu_lock import gpu_slot


def main() -> None:
    login, hold = sys.argv[1], float(sys.argv[2])
    with gpu_slot(login, "segmentation"):
        print("ready", flush=True)
        time.sleep(hold)


if __name__ == "__main__":
    main()
