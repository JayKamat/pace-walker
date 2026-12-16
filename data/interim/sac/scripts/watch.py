"""Live view of headless training runs and the machine. Ctrl-C to quit.

    uv run python data/interim/sac/scripts/watch.py [seconds between refreshes]

Top: load, memory, thermal state, battery, busiest processes. Below: every curve.csv under
runs/ that changed in the last 15 minutes, with steps done, speed, time left and the latest
evaluation (mean over loads). Reads files only; it never touches the runs.
"""

import csv
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUNS = ROOT / "runs"
RECENT_S = 15 * 60
B, DIM, RED, YEL, GRN, END = "\033[1m", "\033[2m", "\033[31m", "\033[33m", "\033[32m", "\033[0m"


def sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return ""


def bar(frac: float, width: int = 24) -> str:
    n = int(max(0.0, min(1.0, frac)) * width)
    return "█" * n + "░" * (width - n)


def system_lines() -> list[str]:
    cores = os.cpu_count() or 1
    load1 = os.getloadavg()[0]
    color = RED if load1 > cores else YEL if load1 > 0.7 * cores else GRN
    free = re.search(r"(\d+)%", sh("memory_pressure | tail -1"))
    used = 100 - int(free.group(1)) if free else None
    therm = sh("pmset -g therm")
    limit = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", therm)
    if limit and int(limit.group(1)) < 100:
        heat = f"{RED}THROTTLED to {limit.group(1)} % CPU speed{END}"
    elif "No thermal warning" in therm or limit:
        heat = f"{GRN}normal (no thermal warning){END}"
    else:
        heat = f"{YEL}{' '.join(therm.split())[:60]}{END}"
    batt = sh("pmset -g batt | tail -1").split("\t")[-1].split(" present")[0].strip()
    lines = [
        f"{B}Machine{END}  {time.strftime('%H:%M:%S')}",
        f"  CPU load   {color}{bar(load1 / cores)}{END} {load1:4.1f} of {cores} cores busy",
        f"  Memory     {bar((used or 0) / 100)} {used if used is not None else '?'} % used",
        f"  Heat       {heat}",
        f"  Battery    {batt}",
        f"  Mem guard  {(Path(__file__).resolve().parent.parent / 'mem_guard.status').read_text().strip() if (Path(__file__).resolve().parent.parent / 'mem_guard.status').exists() else 'not running'}",
        f"{DIM}  busiest processes (% of one core, memory):{END}",
    ]
    for row in sh("ps -Ao pcpu,rss,comm -r | sed -n 2,5p").splitlines():
        cpu, rss, comm = row.split(None, 2)
        lines.append(
            f"{DIM}    {float(cpu):5.0f} %  {int(rss) / 1e6:4.1f} GB  {Path(comm).name}{END}"
        )
    return lines


def target_steps(curve: Path) -> int | None:  # needs Python 3.10+ (use uv run)
    for folder in (curve.parent, curve.parent.parent, curve.parent.parent.parent):
        cfg = folder / "config.yaml"
        if cfg.exists():
            m = re.search(r"^(?:steps|stage_steps):\s*(\d+)", cfg.read_text(), re.M)
            if m:
                return int(m.group(1))
        m = re.search(r"_(\d{4,})$", folder.name)
        if m:
            return int(m.group(1))
    return None


def run_lines() -> list[str]:
    now = time.time()
    curves = [c for c in RUNS.glob("**/seed*/**/curve.csv") if now - c.stat().st_mtime < RECENT_S]
    curves += [c for c in RUNS.glob("*/*/curve.csv") if now - c.stat().st_mtime < RECENT_S]
    curves += [c for c in RUNS.glob("*/curve.csv") if now - c.stat().st_mtime < RECENT_S]
    curves = [c for c in curves if "stopped_" not in str(c)]  # runs set aside by hand
    lines = [f"{B}Training runs{END} (updated in the last 15 min)"]
    if not curves:
        return lines + ["  none running"]
    for curve in sorted(set(curves)):
        rows = list(csv.DictReader(open(curve)))
        name = str(curve.parent.relative_to(RUNS))
        if not rows:
            lines.append(f"  {name:42s} starting…")
            continue
        if "iteration" in rows[0]:  # Go1 PPO fine-tune: progress in iterations
            last = [r for r in rows if r["iteration"] == rows[-1]["iteration"]]
            it, wall = int(last[0]["iteration"]), float(last[0]["wall_s"])
            cfg = curve.parent / "config.yaml"
            m = re.search(r"^iterations:\s*(\d+)", cfg.read_text(), re.M) if cfg.exists() else None
            total = int(m.group(1)) if m else None
            idle = now - curve.stat().st_mtime
            if total and it < total:
                left = f"{(total - it) * wall / max(it, 1) / 60:4.0f} min left" if it else " starting"
                prog = f"{bar(it / total, 16)} {100 * it / total:3.0f} %"
            else:
                left, prog = ("finished" if idle > 90 else "          "), bar(1.0, 16) + " done"
            setup = ""
            if cfg.exists():
                import yaml

                c = yaml.safe_load(cfg.read_text()) or {}
                lo, hi = (c.get("loads") or [0, 0])[:2]
                setup = (f"{c.get('robot', '?')}, {c.get('payload_layout', 'top')} load, "
                         f"{100 * lo:.0f}-{100 * hi:.0f} % of body mass")
            lines += [f"  {B}{name}{END}",
                      f"    setup     {setup}",
                      f"    progress  {prog}  iteration {it} of {total or '?'}  {left.strip()}",
                      "    tests     share of test walks that fell, by load:"]
            lines += [f"              {100 * float(r['load']):4.0f} % load  {bar(float(r['fell_frac']), 12)} "
                      f"{100 * float(r['fell_frac']):3.0f} %" for r in last]
            lines.append("")
            continue
        last = [r for r in rows if r["step"] == rows[-1]["step"]]
        step, wall = int(float(last[0]["step"])), float(last[0]["wall_s"])
        first = int(float(rows[0]["step"]))
        steps_seen = sorted({int(float(r["step"])) for r in rows})
        gap = steps_seen[1] - steps_seen[0] if len(steps_seen) > 1 else first
        done_here = step - first + gap  # steps taken in this file (a fine-tune stage starts late)
        total = target_steps(curve)
        mean = lambda k: sum(float(r[k]) for r in last) / len(last)  # noqa: E731
        rate = done_here / wall if wall > 0 else 0
        idle = now - curve.stat().st_mtime
        if total and step < total and rate > 0:
            left = f"{(total - step) / rate / 60:4.0f} min left"
            prog = f"{bar(step / total, 16)} {100 * step / total:3.0f} %"
        else:
            left, prog = ("finished" if idle > 90 else "          "), bar(1.0, 16) + " done"
        lines.append(
            f"  {name:42s} {prog}  {step:>8,d} steps  {rate:4.0f}/s  {left}  "
            f"return {mean('eval_return'):6.0f}  speed {mean('speed_mps'):.2f} m/s  "
            f"fell {100 * mean('fell_frac'):3.0f} %"
        )
    return lines


JOB_RE = re.compile(r"(data/interim/\S+/scripts/(\w+)\.py|pace (?:-v )?(?:run \S+|[a-z][\w-]+)|pytest)(.*)")


def job_lines() -> list[str]:
    """Every project job, not only training: evaluations, sweeps, route runs, videos, pace
    commands, tests. CPU is the job plus all its worker processes; RAM likewise."""
    out = sh("ps -Ao pid,ppid,etime,pcpu,rss,command")
    procs = {}
    for line in out.splitlines()[1:]:
        parts = line.split(None, 5)
        if len(parts) == 6:
            pid, ppid, et, cpu, rss, cmd = parts
            procs[pid] = (ppid, et, float(cpu), int(rss), cmd)
    kids = {}
    for pid, (ppid, *_rest) in procs.items():
        kids.setdefault(ppid, []).append(pid)

    def tree(pid):
        todo, seen = [pid], []
        while todo:
            p = todo.pop()
            seen.append(p)
            todo += kids.get(p, [])
        return seen

    jobs = []
    for pid, (ppid, et, cpu, rss, cmd) in procs.items():
        m = JOB_RE.search(cmd)
        if not m or any(k in cmd for k in ("watch.py", "mem_guard", "uv run", "pgrep", "zsh -c", "sed ")):
            continue
        if ppid in procs and JOB_RE.search(procs[ppid][4]) and "uv run" not in procs[ppid][4]:
            continue  # a worker of a job already listed
        t = tree(pid)
        cpu_all = sum(procs[q][2] for q in t)
        ram = sum(procs[q][3] for q in t) / 1e6
        name = m.group(2) or m.group(1).split()[-1].replace(".yaml", "").split("/")[-1]
        jobs.append((name, et, cpu_all, ram, len(t) - 1, m.group(3).strip()[:70]))
    lines = [f"{B}Jobs running{END} (training, sweeps, evaluations, videos, tests)"]
    if not jobs:
        return lines + ["  none"]
    for name, et, cpu, ram, nw, args in jobs:
        lines += [f"  {B}{name}{END}",
                  f"    running {et:>9}   {cpu / 100:4.1f} cores   {ram:4.1f} GB   {nw} workers"]
        if args:
            lines.append(f"    {DIM}{args}{END}")
    return lines


def bring_to_front() -> None:
    """Pop this monitor window to the front (a new training run just started)."""
    script = ('tell application "Terminal"\n repeat with w in windows\n try\n'
              ' if custom title of selected tab of w is "PACE live monitor" then set index of w to 1\n'
              ' end try\n end repeat\n activate\nend tell')
    subprocess.run(["osascript", "-e", script], capture_output=True, timeout=5)


def active_runs() -> set:
    now = time.time()
    return {str(c.parent) for c in RUNS.glob("**/curve.csv") if now - c.stat().st_mtime < 120}


def main() -> None:
    if "--once" in sys.argv:  # print one snapshot without colours (for sharing)
        out = system_lines() + [""] + job_lines() + [""] + run_lines()
        print(re.sub(r"\033\[[0-9;]*m", "", "\n".join(out)))
        return
    every = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
    seen = active_runs()
    try:
        while True:
            jl = [j for j in job_lines()[1:] if not j.startswith("    ")]
            runs = active_runs() | {"job:" + j.strip() for j in jl if j.strip() != "none"}
            if runs - seen:  # a training run started: show it
                bring_to_front()
            seen |= runs
            out = (
                system_lines()
                + [""]
                + job_lines()
                + [""]
                + run_lines()
                + ["", f"{DIM}refreshes every {every:g} s · Ctrl-C to quit · simulation only{END}"]
            )
            sys.stdout.write("\033[2J\033[H" + "\n".join(out) + "\n")
            sys.stdout.flush()
            time.sleep(every)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
