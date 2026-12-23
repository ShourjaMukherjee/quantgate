"""LoRA fine-tune Qwen3 with mlx-lm, then fuse the adapter into an HF-format model.

Run: uv run --with mlx-lm==0.32.2 python scripts/train_lora.py
"""

import argparse
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from quantgate.prompt import messages
from quantgate.schema import Example

ROOT = Path(__file__).resolve().parents[1]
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


def mlx(*args) -> None:
    subprocess.run([sys.executable, "-m", "mlx_lm", *map(str, args)], check=True)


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
    args = p.parse_args()
    args.model = args.model or MODELS[args.size]
    args.name = args.name or f"qwen3-{args.size}"
    for key, value in PRESETS[args.size].items():
        if getattr(args, key) is None:
            setattr(args, key, value)

    adapter = args.out / "adapters" / args.name
    fused = args.out / "models" / f"{args.name}-fused"
    write_split(args, adapter / "data")
    mlx(
        "lora", "--train", "--mask-prompt", "--grad-checkpoint",
        "--model", args.model,
        "--data", adapter / "data",
        "--adapter-path", adapter,
        "--iters", args.iters,
        "--batch-size", args.batch_size,
        "--num-layers", args.num_layers,
        "--max-seq-length", args.max_seq_length,
        "--learning-rate", args.learning_rate,
        "--steps-per-eval", 100,
        "--save-every", 100,
        "--seed", args.seed,
    )  # fmt: skip
    mlx("fuse", "--model", args.model, "--adapter-path", adapter, "--save-path", fused)
    restore_tokenizer(args.model, fused)
    print(f"fused model: {fused}")


if __name__ == "__main__":
    main()
