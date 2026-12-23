"""Download the Qwen3-1.7B GGUF ladder into models/.

One repo for every step keeps the quantizer constant. All quantized files there were made with
unsloth's importance matrix; BF16 is the unquantized reference.
"""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "unsloth/Qwen3-1.7B-GGUF"
REVISION = "d7f544eead698dbd1f15126ef60b45a1e1933222"
LADDER = ["BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"]
MODELS = Path(__file__).resolve().parents[1] / "models"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", help=f"comma-separated subset of {','.join(LADDER)}")
    args = ap.parse_args(argv)
    quants = args.only.split(",") if args.only else LADDER
    if unknown := set(quants) - set(LADDER):
        ap.error(f"unknown quant: {', '.join(sorted(unknown))}")
    for quant in quants:
        name = f"Qwen3-1.7B-{quant}.gguf"
        path = hf_hub_download(REPO, name, revision=REVISION, local_dir=MODELS, token=False)
        print(f"{path}  {Path(path).stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
