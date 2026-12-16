"""Memory guard for long training runs on the Mac. Ctrl-C to stop.

    uv run python data/interim/sac/scripts/mem_guard.py [--budget-gb 8] [--pause-below 15] [--resume-above 25]

Every 10 s it checks (1) the memory macOS charges to our training processes (including compressed pages) (``pace run`` and its
workers) and (2) the system's free-memory share (``memory_pressure``). If training uses more
than its budget, or free memory falls below ``--pause-below`` %, it PAUSES the training
(SIGSTOP, nothing is lost) and resumes it (SIGCONT) once memory is back above
``--resume-above`` % and under budget. Status goes to data/interim/sac/mem_guard.status
(the live monitor shows it) and every action to mem_guard.log. When a training run starts it
also opens the single "PACE live monitor" Terminal window, or brings it to the front.
"""

import argparse
import os
import re
import signal
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
STATUS, LOG = HERE / "mem_guard.status", HERE / "mem_guard.log"


def sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return ""


def training_pids() -> list[int]:
    """Our heavy jobs: training (pace run) and the evaluation, sweep and video scripts."""
    roots = [int(p) for p in sh("pgrep -f 'pace run|data/interim/.*/scripts/'").split()]
    roots = [p for p in roots if "watch.py" not in sh(f"ps -o command= -p {p}")
             and "mem_guard" not in sh(f"ps -o command= -p {p}")]
    pids = set(roots)
    for r in roots:  # workers are children (spawned processes)
        pids.update(int(p) for p in sh(f"pgrep -P {r}").split())
        for c in list(pids):
            pids.update(int(p) for p in sh(f"pgrep -P {c}").split())
    return sorted(pids)


def footprint_gb(pids) -> float:
    """Memory macOS charges to these processes, including compressed and swapped pages (what
    the Force Quit window shows), not just resident memory."""
    if not pids:
        return 0.0
    out = sh("top -l 1 -stats pid,mem -n 400")
    unit = {"B": 1e-9, "K": 1e-6, "M": 1e-3, "G": 1.0}
    want, total = set(pids), 0.0
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in want:
            m = re.match(r"([\d.]+)([BKMG])", parts[1])
            if m:
                total += float(m.group(1)) * unit[m.group(2)]
    return total


def free_pct() -> int:
    m = re.search(r"(\d+)%", sh("memory_pressure | tail -1"))
    return int(m.group(1)) if m else 100


def log(msg: str) -> None:
    with open(LOG, "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}\n")


def main() -> None:
    # a plain kill (SIGTERM) must still resume anything paused (the finally block below)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(0)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-gb", type=float, default=12.0)
    ap.add_argument("--pause-below", type=int, default=15)
    ap.add_argument("--resume-above", type=int, default=25)
    a = ap.parse_args()
    paused: list[int] = []
    was_training = False
    log(f"guard started: training budget {a.budget_gb} GB, pause below {a.pause_below} % free")
    try:
        while True:
            pids = training_pids()
            if pids and not was_training:  # a run just started: open or raise the monitor
                subprocess.run([str(Path(__file__).with_name("monitor.sh"))], capture_output=True)
            was_training = bool(pids)
            used, free = footprint_gb(pids), free_pct()
            over = used > a.budget_gb or free < a.pause_below
            if over and pids and not paused:
                for p in pids:
                    try:
                        os.kill(p, signal.SIGSTOP)
                    except ProcessLookupError:
                        pass
                paused = pids
                log(f"PAUSED training ({used:.1f} GB used, {free} % free)")
            elif paused and free >= a.resume_above and used <= a.budget_gb:
                for p in paused:
                    try:
                        os.kill(p, signal.SIGCONT)
                    except ProcessLookupError:
                        pass
                log(f"resumed training ({used:.1f} GB used, {free} % free)")
                paused = []
            state = "PAUSED" if paused else ("ok" if pids else "no training running")
            STATUS.write_text(f"{state}: training {used:.1f} of {a.budget_gb:g} GB budget, "
                              f"system {free} % free ({time.strftime('%H:%M:%S')})\n")
            time.sleep(10)
    finally:
        for p in paused:  # never leave training frozen when the guard stops
            try:
                os.kill(p, signal.SIGCONT)
            except ProcessLookupError:
                pass
        log("guard stopped")


if __name__ == "__main__":
    main()
