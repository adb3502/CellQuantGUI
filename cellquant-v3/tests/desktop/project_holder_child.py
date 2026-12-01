"""Child process for the project-lock tests: another engine holding a project.

Usage: python project_holder_child.py <output_dir> <login> <hold_seconds>
Prints "ready" once the lock is held so the parent knows when to start.
"""
import sys
import time
from pathlib import Path

from cellquant.sessions.project_lock import ProjectLock


def main() -> None:
    output_dir, login, hold = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3])
    lock = ProjectLock(output_dir)
    if not lock.acquire(login):
        print("busy", flush=True)
        sys.exit(1)
    print("ready", flush=True)
    time.sleep(hold)
    lock.release()


if __name__ == "__main__":
    main()
