"""Train, export, run the ladder, report. Skips finished work, so rerunning it resumes.

Run: uv run python scripts/run_pipeline.py [--dry-run]
Pause: Ctrl-C (or SIGTERM). Locks are released and child processes stopped.
"""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT.parent / ".model-lock"
NAME = "qwen3-1.7b"
ITERS = 600
MLX = ["uv", "run", "--with", "mlx-lm==0.32.2"]
PY = [sys.executable]
GGUF = f"models/{NAME}-gguf/{NAME}"
FUSED = ROOT / f"models/{NAME}-fused"
MIN_FREE = 25  # percent of system memory that must stay free
SECOND_JOB_FREE = 48  # needed before a second llama-server starts
MIN_SANITY_EXACT = 0.6

# (variant, model, extra runner arguments), in order of importance
F16 = ("ft-f16", f"{GGUF}-f16.gguf", [])
QUANTS = [
    "q4_k_m", "q8_0", "q3_k_m", "q2_k", "q3_k_m-imat-domain", "q3_k_m-imat-generic",
    "q4_k_m-imat-domain", "q4_k_m-imat-generic", "q6_k", "q5_k_m",
]  # fmt: skip
JOBS = [
    F16,
    *((f"ft-{q}", f"{GGUF}-{q}.gguf", []) for q in QUANTS),
    ("ft-q4_k_m-nc", f"{GGUF}-q4_k_m.gguf", ["--no-constrain"]),
    ("base-q8_0", "models/Qwen3-1.7B-Q8_0.gguf", []),
    ("ft-f16-nc", F16[1], ["--no-constrain"]),
]
ALONE = {"ft-f16", "ft-f16-nc"}  # F16 never shares the machine

children: list[subprocess.Popen] = []


def log(*parts) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def interrupt(*_) -> None:
    """Raise once, so a second Ctrl-C cannot cut off the cleanup and leave the lock behind."""
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, signal.SIG_IGN)
    raise KeyboardInterrupt


def spawn(cmd: list, **kwargs) -> subprocess.Popen:
    """Own process group, so a pause can stop a step together with its grandchildren."""
    proc = subprocess.Popen([str(c) for c in cmd], cwd=ROOT, start_new_session=True, **kwargs)
    children.append(proc)
    return proc


def stop_children() -> None:
    for proc in children:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGINT)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)


def sh(cmd: list, memory_csv: str | None = None) -> None:
    log("+", *cmd)
    proc = spawn(cmd)
    if memory_csv:
        spawn([*PY, "scripts/sample_memory.py", proc.pid, memory_csv])
    if proc.wait():
        sys.exit(f"step failed with code {proc.returncode}: {cmd}")


def dead_own_lock(owner: str) -> bool:
    """True for a lock this driver left behind when it was killed. Never true for others'."""
    mine = re.match(r"quantgate, .*pid (\d+)", owner)
    if not mine:
        return False
    try:
        os.kill(int(mine[1]), 0)
    except ProcessLookupError:
        return True
    return False


@contextmanager
def lock(gigabytes: int, phase: str):
    for _ in range(20):
        try:
            LOCK.mkdir()
            break
        except FileExistsError:
            owner = LOCK / "owner"
            held = owner.read_text() if owner.exists() else "?"
            if dead_own_lock(held):
                shutil.rmtree(LOCK)
                continue
            log("lock held:", held)
            time.sleep(180)
    else:
        sys.exit("lock still held after 60 minutes")
    try:
        (LOCK / "owner").write_text(f"quantgate, {gigabytes} GB, {phase}, pid {os.getpid()}\n")
        yield
    finally:
        stop_children()
        shutil.rmtree(LOCK)
        log("lock released after", phase)


def free_percent() -> int:
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True, check=True).stdout
    return int(out.split()[-1].rstrip("%"))


def voice_ui() -> bool:
    out = subprocess.run(["ps", "-axo", "command="], capture_output=True, text=True, check=True)
    return any(
        re.search(r"(?i)(python[\d.]*|uv run) +(\S*/)?app\.py", c) for c in out.stdout.splitlines()
    )


def newer(target: Path, source: Path) -> bool:
    return target.exists() and source.exists() and target.stat().st_mtime > source.stat().st_mtime


def finished(directory: str, variant: str, model: str, n: int) -> bool:
    meta = ROOT / directory / variant / "run.json"
    return newer(meta, ROOT / model) and json.loads(meta.read_text())["n_examples"] == n


def add_note(directory: Path, text: str) -> None:
    path = directory / "run.json"
    meta = json.loads(path.read_text())
    meta["notes"] += "; " + text
    path.write_text(json.dumps(meta, indent=2) + "\n")


def start_run(job, out: str, data: str, extra: list) -> dict:
    variant, model, args = job
    directory = ROOT / out / variant
    directory.mkdir(parents=True, exist_ok=True)
    if not (directory / "preds.jsonl").exists():  # markers survive a resume, not a fresh run
        (directory / "parallel").unlink(missing_ok=True)
        (directory / "noisy").unlink(missing_ok=True)
    if voice_ui():
        (directory / "noisy").touch()
    cmd = [*PY, "-m", "quantgate.runner", "--variant", variant, "--model", model]
    cmd += ["--data", data, "--out", out, *args, *extra]
    log("start", variant, f"free {free_percent()}%")
    with (directory / "runner.log").open("a") as f:
        proc = spawn(cmd, stdout=f, stderr=subprocess.STDOUT)
    if variant == "ft-f16" and out == "results":
        spawn([*PY, "scripts/sample_memory.py", proc.pid, "results/memory_f16.csv"])
    return {"job": job, "dir": directory, "proc": proc, "t": time.time()}


def finish_run(run: dict) -> None:
    directory, variant = run["dir"], run["job"][0]
    if run["proc"].returncode:
        sys.exit(f"{variant} failed, see {directory / 'runner.log'}")
    if voice_ui():
        (directory / "noisy").touch()
    if (directory / "parallel").exists():
        add_note(directory, "parallel run: timings not valid")
    if (directory / "noisy").exists():
        add_note(directory, "noisy timing: voice UI running")
    log("done", variant, f"{time.time() - run['t']:.0f}s")


def score(variant: str, data: str = "data/test.jsonl", out: str = "results") -> None:
    cmd = [*PY, "-m", "quantgate.score", "--data", data, "--run", f"{out}/{variant}"]
    base = f"{out}/ft-f16"
    if variant not in ("ft-f16", "base-q8_0") and (ROOT / base / "run.json").exists():
        cmd += ["--baseline", base]
    sh(cmd)
    gate = [*PY, "-m", "quantgate.gate", "--scores", f"{out}/{variant}/scores.json"]
    subprocess.run(gate, cwd=ROOT, check=False)  # exit 1 means BLOCK, not a failed step


def accuracy_ladder(n: int) -> None:
    queue = [j for j in JOBS if not finished("results", j[0], j[1], n)]
    running: list[dict] = []
    low = 0
    while queue or running:
        while queue and len(running) < 2:
            if running and (
                queue[0][0] in ALONE
                or running[0]["job"][0] in ALONE
                or free_percent() < SECOND_JOB_FREE
                or time.time() - running[0]["t"] < 30
            ):
                break
            running.append(start_run(queue.pop(0), "results", "data/test.jsonl", []))
            if len(running) == 2:
                for r in running:
                    (r["dir"] / "parallel").touch()
        time.sleep(20)
        low = low + 1 if free_percent() < MIN_FREE else 0
        if low >= 6 and len(running) == 2:  # 2 minutes under the floor
            r = running.pop()
            log("low memory: stopping", r["job"][0], "(it resumes later)")
            os.killpg(r["proc"].pid, signal.SIGINT)
            r["proc"].wait()
            queue.insert(0, r["job"])
            low = 0
        for r in running[:]:
            if r["proc"].poll() is not None:
                running.remove(r)
                finish_run(r)
                score(r["job"][0])


def latency_pass() -> None:
    for job in JOBS:
        if not finished("results/latency", job[0], job[1], 50):
            run = start_run(job, "results/latency", "data/test.jsonl", ["--limit", "50"])
            run["proc"].wait()
            finish_run(run)


def plot_memory() -> None:
    csv = ROOT / f"results/train_memory_{NAME}.csv"
    if csv.exists():
        sh([*PY, "scripts/sample_memory.py", "--plot", csv.with_suffix(".png"), csv,
            "--events", f"results/train_{NAME}.json"])  # fmt: skip


def phases(n_test: int):
    """(name, done?, lock GB, action) in order. `done` is re-checked right before running."""
    adapter = ROOT / "adapters" / NAME
    calibration = [ROOT / f"models/calibration/{c}.txt" for c in ("domain", "generic")]
    export = [*PY, "scripts/export_gguf.py", "--model", FUSED]

    def trained():
        complete = adapter / "complete"
        return (
            complete.exists()
            and int(complete.read_text()) == ITERS
            and newer(FUSED / ".done", adapter / "adapters.safetensors")
        )

    def train():
        sh([*MLX, "python", "scripts/train_lora.py", "--size", "1.7b", "--resume"])
        plot_memory()

    def exported(quants):
        files = [f"{GGUF}-f16.gguf", *(f"{GGUF}-{q}.gguf" for q in quants)]
        return all(newer(ROOT / f, FUSED / ".done") for f in files)

    def sanity_ok():
        scores = ROOT / "results/sanity/ft-f16/scores.json"
        if not newer(scores, ROOT / f"{GGUF}-f16.gguf"):
            return False
        return json.loads(scores.read_text())["overall"]["exact_match"] >= MIN_SANITY_EXACT

    def sanity():
        sh([*export, "--sanity"], f"results/memory_export_{NAME}.csv")
        for job in (F16, JOBS[1]):
            run = start_run(job, "results/sanity", "data/smoke100.jsonl", [])
            run["proc"].wait()
            finish_run(run)
            score(job[0], "data/smoke100.jsonl", "results/sanity")
        if not sanity_ok():
            sys.exit(
                f"sanity gate failed: fine-tuned F16 under {MIN_SANITY_EXACT:.0%}; debug first"
            )

    def calibrate():
        sh([*MLX, "--with", "pyarrow", "python", "scripts/make_calibration.py",
            "--model", "Qwen/Qwen3-1.7B"])  # fmt: skip

    return [
        ("train", trained, 9, train),
        ("sanity", sanity_ok, 6, sanity),
        ("calibration", lambda: all(c.exists() for c in calibration), 0, calibrate),
        ("export", lambda: exported(QUANTS), 6,
         lambda: sh(export, f"results/memory_imatrix_{NAME}.csv")),
        ("accuracy", lambda: all(finished("results", j[0], j[1], n_test) for j in JOBS), 8,
         lambda: accuracy_ladder(n_test)),
        ("latency", lambda: all(finished("results/latency", j[0], j[1], 50) for j in JOBS), 6,
         latency_pass),
    ]  # fmt: skip


def report() -> None:
    old = ROOT / "results/old_smoke"
    for name in (f"{NAME}-q8_0", f"{NAME}-q4_k_m"):  # 100-note runs: keep out of the report
        if (ROOT / "results" / name).exists():
            old.mkdir(exist_ok=True)
            (ROOT / "results" / name).rename(old / name)
    for job in JOBS:  # rescore so the solo latency numbers are picked up
        score(job[0])
    sh([*PY, "-m", "quantgate.report", "--results", "results", "--out", "results/REPORT.md"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    for signum in (signal.SIGINT, signal.SIGTERM):  # SIGINT is ignored in background shells
        signal.signal(signum, interrupt)
    n_test = sum(1 for line in (ROOT / "data/test.jsonl").read_text().splitlines() if line)
    if not args.dry_run:  # exits by itself with this process
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    try:
        for name, done, gigabytes, action in phases(n_test):
            if done():
                log(f"skip {name}: done")
            elif args.dry_run:
                log(f"would run {name}" + (f" (lock, {gigabytes} GB)" if gigabytes else ""))
            elif gigabytes:
                log(
                    "phase",
                    name,
                    f"free {free_percent()}%",
                    "voice UI running" if voice_ui() else "",
                )
                with lock(gigabytes, name):
                    action()
            else:
                action()
        if args.dry_run:
            log("would run report")
        else:
            report()
    except KeyboardInterrupt:
        log("paused; run the same command to resume")
        sys.exit(130)
    finally:
        stop_children()


if __name__ == "__main__":
    main()
