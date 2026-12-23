"""Write the two imatrix calibration texts.

domain.txt:  full training conversations (prompt, note, target) in the model's chat template.
generic.txt: WikiText-2 raw, test split (CC BY-SA 3.0), Salesforce/wikitext on Hugging Face.

Run: uv run --with mlx-lm==0.32.2 --with pyarrow python scripts/make_calibration.py
"""

import argparse
import random
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from train_lora import MODELS, ROOT, chat, load_examples
from transformers import AutoTokenizer


def domain_text(data: Path, model: str, max_chars: int, seed: int) -> str:
    tokenizer = AutoTokenizer.from_pretrained(model)
    examples = load_examples(data)
    random.Random(seed).shuffle(examples)
    parts, size = [], 0
    for example in examples:
        if size >= max_chars:
            break
        parts.append(tokenizer.apply_chat_template(chat(example), tokenize=False))
        size += len(parts[-1])
    return "".join(parts)


def generic_text(n_chars: int) -> str:
    path = hf_hub_download(
        "Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset"
    )
    return "".join(pq.read_table(path)["text"].to_pylist())[:n_chars]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=MODELS["4b"], help="source of the chat template")
    p.add_argument("--data", type=Path, default=ROOT / "data/train.jsonl")
    p.add_argument("--out", type=Path, default=ROOT / "models/calibration")
    p.add_argument("--max-chars", type=int, default=400_000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    domain = domain_text(args.data, args.model, args.max_chars, args.seed)
    generic = generic_text(len(domain))
    for name, text in (("domain", domain), ("generic", generic)):
        (args.out / f"{name}.txt").write_text(text)
        print(f"{args.out / name}.txt: {len(text)} chars")


if __name__ == "__main__":
    main()
