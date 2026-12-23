"""Record a process tree's memory to CSV until it exits, or plot such a CSV.

sample:  python scripts/sample_memory.py PID OUT.csv [--interval 10]
plot:    python scripts/sample_memory.py --plot OUT.png IN.csv [--events results/train_x.json]
"""

import argparse
import csv
import ctypes
import json
import subprocess
import time
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path

COLUMNS = [
    "time", "elapsed_s", "rss_mb", "footprint_mb", "footprint_peak_mb", "swap_used_mb",
    "system_free_pct",
]  # fmt: skip


def out(*cmd: str) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout


def usage(pid: int) -> tuple[float, float, float] | None:
    """(resident, phys_footprint, lifetime peak) in MB: the counters `footprint PID` prints."""
    info = (ctypes.c_uint64 * 64)()
    if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(pid, 4, ctypes.byref(info)):
        return None
    return tuple(info[2 + i] / 2**20 for i in (6, 7, 28))


def tree(root: int) -> list[int]:
    pairs = [line.split() for line in out("ps", "-axo", "pid=,ppid=").splitlines()]
    pids = [root]
    for pid in pids:
        pids += [int(c) for c, parent in pairs if int(parent) == pid]
    return pids


def sample(root: int, path: Path, interval: float) -> None:
    start = time.time()
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(COLUMNS)
        while True:
            # The largest process of the tree: wrappers such as `uv run` are tiny.
            live = [u for pid in tree(root) if (u := usage(pid)) and u[1] > 0]
            if not (u := usage(root)) or u[1] <= 0 or not live:
                return
            swap = out("sysctl", "-n", "vm.swapusage").split("used = ")[1].split("M")[0]
            free = out("memory_pressure").split()[-1].rstrip("%")
            values = [round(x) for x in max(live, key=lambda u: u[1])]
            writer.writerow(
                [time.strftime("%H:%M:%S"), round(time.time() - start), *values, swap, free]
            )
            f.flush()
            time.sleep(interval)


def plot(png: Path, source: Path, events: Path | None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(source.open()))
    if not rows:
        return
    clock = [datetime.strptime(r["time"], "%H:%M:%S").time() for r in rows]
    # The CSV has no dates: the file's last write dates the last row, a backwards step is midnight.
    days = [0]
    for before, after in pairwise(clock):
        days.append(days[-1] + (after < before))
    last = datetime.fromtimestamp(source.stat().st_mtime).date()
    times = [
        datetime.combine(last - timedelta(days[-1] - d), t)
        for d, t in zip(days, clock, strict=True)
    ]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for column, label in (
        ("footprint_mb", "footprint"),
        ("rss_mb", "RSS"),
        ("swap_used_mb", "swap"),
    ):
        ax.plot(times, [float(r[column]) / 1024 for r in rows], label=label)
    if events and events.exists():
        data = json.loads(events.read_text())
        for kind, style in (("val", ":"), ("checkpoints", "--")):
            for e in data.get(kind, []):
                ax.axvline(datetime.fromtimestamp(e["time"]), color="grey", ls=style, lw=0.8)
        ax.set_title("dotted: validation, dashed: checkpoint")
    ax.set_ylabel("GB")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(png, dpi=150)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("args", nargs="+", help="PID OUT.csv, or IN.csv with --plot")
    p.add_argument("--interval", type=float, default=10)
    p.add_argument("--plot", type=Path)
    p.add_argument("--events", type=Path)
    a = p.parse_args()
    if a.plot:
        plot(a.plot, Path(a.args[0]), a.events)
    else:
        sample(int(a.args[0]), Path(a.args[1]), a.interval)


if __name__ == "__main__":
    main()
