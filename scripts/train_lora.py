"""LoRA fine-tune Qwen3 with mlx-lm, then fuse the adapter into an HF-format model.

Run: uv run --with mlx-lm==0.32.2 python scripts/train_lora.py [--resume]

Every segment (first run and each resume) trains in adapters/<name>/seg-<start iteration>/.
"""

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from quantgate.prompt import messages
from quantgate.schema import Example

ROOT = Path(__file__).resolve().parents[1]
SAMPLER = ROOT / "scripts/sample_memory.py"
SAVE_EVERY = 50
MODELS = {"4b": "Qwen/Qwen3-4B-Instruct-2507", "1.7b": "Qwen/Qwen3-1.7B"}
# Sized for 16 GB unified memory.
PRESETS = {
    "4b": {"batch_size": 1, "num_layers": 8, "iters": 800},
    "1.7b": {"batch_size": 2, "num_layers": 16, "iters": 600},
}
TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
    "chat_template.jinja",
]


def chat(example: Example) -> list[dict]:
    target = example.gold.model_dump_json()
    return [*messages(example.note), {"role": "assistant", "content": target}]


def load_examples(path: Path) -> list[Example]:
    lines = path.read_text().splitlines()
    return [Example.model_validate_json(line) for line in lines if line.strip()]


def write_split(args, out: Path) -> None:
    examples = load_examples(args.data)
    random.Random(args.seed).shuffle(examples)
    n_valid = max(args.batch_size, round(len(examples) * args.valid_frac))
    if len(examples) - n_valid < args.batch_size:
        sys.exit(f"{args.data}: only {len(examples)} examples")

    # mlx-lm truncates from the end, which would cut off the target JSON.
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    lengths = [len(tokenizer.apply_chat_template(chat(e), return_dict=False)) for e in examples]
    print(f"{len(examples)} examples, longest {max(lengths)} tokens")
    if max(lengths) > args.max_seq_length:
        sys.exit(f"raise --max-seq-length above {max(lengths)}")

    out.mkdir(parents=True, exist_ok=True)
    for split, rows in (("valid", examples[:n_valid]), ("train", examples[n_valid:])):
        text = "".join(json.dumps({"messages": chat(e)}) + "\n" for e in rows)
        (out / f"{split}.jsonl").write_text(text)


def interrupt(*_) -> None:
    """Raise once: `uv run` forwards a signal the process group already got."""
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, signal.SIG_IGN)
    raise KeyboardInterrupt


def mlx(args: list, memory_csv: Path, log: Path | None = None) -> None:
    """Run mlx_lm with a memory sampler attached from the first second."""
    proc = subprocess.Popen(
        [sys.executable, "-m", "mlx_lm", *map(str, args)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    sampler = subprocess.Popen([sys.executable, SAMPLER, str(proc.pid), memory_csv])
    logfile = log.open("a") if log else None
    try:
        for line in proc.stdout:
            print(line, end="", flush=True)
            if logfile:
                logfile.write(f"{time.time():.0f} {line}")
                logfile.flush()
        if proc.wait():
            sys.exit(f"mlx_lm {args[0]} failed with code {proc.returncode}")
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
        sampler.wait(timeout=60)
        if logfile:
            logfile.close()


def intact(path: Path) -> bool:
    """A kill during a save leaves a short safetensors file."""
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        try:
            header = json.loads(f.read(size))
        except ValueError:
            return False
    ends = [t["data_offsets"][1] for k, t in header.items() if k != "__metadata__"]
    return path.stat().st_size == 8 + size + max(ends, default=0)


def latest_checkpoint(adapter: Path) -> tuple[int, Path | None]:
    """Iterations done in total and the weights that hold them."""
    found = []
    for path in adapter.glob("seg-*/[0-9]*_adapters.safetensors"):
        start = int(path.parent.name.removeprefix("seg-"))
        if intact(path):
            found.append((start + int(path.name.split("_")[0]), path))
    return max(found, default=(0, None))


def loss_curve(adapter: Path, out: Path, iters: int) -> None:
    """Parse the segment logs into one curve; a later segment replaces what it repeats."""
    curve = {"iters": iters, "segments": [], "train": [], "val": [], "checkpoints": []}
    for log in sorted(adapter.glob("seg-*/train.log")):
        start = int(log.parent.name.removeprefix("seg-"))
        for key in ("train", "val", "checkpoints"):
            curve[key] = [e for e in curve[key] if e["iter"] <= start]
        stamps = []
        for line in log.read_text().splitlines():
            stamp, _, text = line.partition(" ")
            stamps.append(int(stamp))
            text = re.sub(r"\x1b\[[0-9;]*m", "", text).strip()
            if m := re.match(r"(\d+)\s+val\s+([\d.]+)", text):
                curve["val"].append(
                    {"iter": start + int(m[1]), "loss": float(m[2]), "time": int(stamp)}
                )
            elif m := re.match(r"(\d+)\s+([\d.]+) [▼▲]\s+([\d,]+)", text):
                curve["train"].append(
                    {"iter": start + int(m[1]), "loss": float(m[2]), "time": int(stamp)}
                )
            elif m := re.match(r"save\s+(\d+)_adapters", text):
                curve["checkpoints"].append({"iter": start + int(m[1]), "time": int(stamp)})
        if stamps:
            curve["segments"].append({"start": start, "wall_s": stamps[-1] - stamps[0]})
    curve["wall_s"] = sum(s["wall_s"] for s in curve["segments"])
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(curve, indent=1) + "\n")


def train(args, adapter: Path) -> None:
    settings = {
        k: getattr(args, k)
        for k in ("model", "batch_size", "num_layers", "learning_rate", "valid_frac", "seed")
    }
    settings["max_seq_length"] = args.max_seq_length
    settings["data_sha256"] = hashlib.sha256(args.data.read_bytes()).hexdigest()
    saved = adapter / "settings.json"
    done, checkpoint = latest_checkpoint(adapter)
    if done and not args.resume:
        sys.exit(f"{adapter} has checkpoints: pass --resume, or delete it to start over")
    if done and json.loads(saved.read_text()) != settings:
        sys.exit(f"settings or data differ from {saved}; delete {adapter} to start over")

    complete = adapter / "complete"
    if complete.exists() and int(complete.read_text()) == args.iters:
        print("training already complete")
        return
    complete.unlink(missing_ok=True)
    write_split(args, adapter / "data")
    saved.write_text(json.dumps(settings, indent=1) + "\n")
    segment = adapter / f"seg-{done:07d}"
    if done < args.iters:
        segment.mkdir(exist_ok=True)
        print(f"training iterations {done + 1}..{args.iters}")
        # Only weights are restored: Adam moments, the LR schedule step and the data order restart.
        # A new seed per segment keeps a resume from replaying the first batches.
        resume = ["--resume-adapter-file", checkpoint] if checkpoint else []
        curve = args.out / "results" / f"train_{args.name}.json"
        try:
            mlx(
                [
                    "lora", "--train", "--mask-prompt", "--grad-checkpoint",
                    "--model", args.model,
                    "--data", adapter / "data",
                    "--adapter-path", segment,
                    "--iters", args.iters - done,
                    "--batch-size", args.batch_size,
                    "--num-layers", args.num_layers,
                    "--max-seq-length", args.max_seq_length,
                    "--learning-rate", args.learning_rate,
                    "--steps-per-eval", 100,
                    "--save-every", SAVE_EVERY,
                    "--seed", args.seed + done,
                    *resume,
                ],
                args.out / "results" / f"train_memory_{args.name}.csv",
                segment / "train.log",
            )  # fmt: skip
        finally:
            loss_curve(adapter, curve, args.iters)
        final = segment / "adapters.safetensors"
    else:
        final, segment = checkpoint, checkpoint.parent
    shutil.copyfile(final, adapter / "adapters.safetensors")
    shutil.copyfile(segment / "adapter_config.json", adapter / "adapter_config.json")
    complete.write_text(str(args.iters))


def restore_tokenizer(model: str, fused: Path) -> None:
    """Replace the tokenizer files mlx-lm re-saved with transformers 5 by the base originals.

    llama.cpp's converter runs on transformers 4 and LoRA does not change the tokenizer.
    """
    if Path(model).is_dir():
        base = Path(model)
    else:
        base = Path(snapshot_download(model, allow_patterns=TOKENIZER_FILES))
    for name in TOKENIZER_FILES:
        (fused / name).unlink(missing_ok=True)
        if (base / name).exists():
            shutil.copyfile(base / name, fused / name)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=MODELS, default="4b")
    p.add_argument("--model", help="HF repo id or local dir; overrides --size's model")
    p.add_argument("--name", help="default: qwen3-<size>")
    p.add_argument("--data", type=Path, default=ROOT / "data/train.jsonl")
    p.add_argument("--out", type=Path, default=ROOT, help="parent of adapters/ and models/")
    p.add_argument("--iters", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--num-layers", type=int)
    p.add_argument("--max-seq-length", type=int, default=2048)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--valid-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="continue from the newest checkpoint")
    p.add_argument("--no-fuse", action="store_true", help="keep the adapter separate")
    args = p.parse_args()
    args.model = args.model or MODELS[args.size]
    args.name = args.name or f"qwen3-{args.size}"
    for key, value in PRESETS[args.size].items():
        if getattr(args, key) is None:
            setattr(args, key, value)

    adapter = args.out / "adapters" / args.name
    fused = args.out / "models" / f"{args.name}-fused"
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, interrupt)
    adapter.mkdir(parents=True, exist_ok=True)
    train(args, adapter)
    if args.no_fuse:
        print(f"adapter: {adapter}")
        return
    marker = fused / ".done"
    weights = adapter / "adapters.safetensors"
    if marker.exists() and marker.stat().st_mtime > weights.stat().st_mtime:
        print("fused model is newer than the adapter; not fusing again")
    else:
        marker.unlink(missing_ok=True)
        mlx(
            ["fuse", "--model", args.model, "--adapter-path", adapter, "--save-path", fused],
            args.out / "results" / f"fuse_memory_{args.name}.csv",
        )
        restore_tokenizer(args.model, fused)
        marker.touch()
    print(f"fused model: {fused}")


if __name__ == "__main__":
    main()
