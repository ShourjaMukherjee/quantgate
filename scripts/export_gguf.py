"""Fused HF model -> F16 GGUF -> quantization ladder, plus imatrix variants.

Run: uv run python scripts/export_gguf.py --model models/qwen3-4b-fused
"""

import argparse
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LADDER = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"]
IMATRIX_TYPES = ["Q4_K_M", "Q3_K_M"]
CORPORA = ["domain", "generic"]
# The converter's own pins (llama.cpp requirements/), kept out of the project env.
CONVERT_DEPS = [
    "torch==2.11.0",
    "transformers==4.57.6",
    "numpy~=2.2.6",
    "sentencepiece>=0.1.98,<0.3.0",
    "protobuf>=4.21.0,<5.0.0",
]

OUT = object()


def run(*cmd) -> None:
    print("+", *cmd, flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def llama_cpp_source(path: Path) -> Path:
    """Homebrew ships no converter, so fetch the source tag matching the installed binaries."""
    if not (path / "convert_hf_to_gguf.py").exists():
        out = subprocess.run(
            ["llama-server", "--version"], capture_output=True, text=True, check=False
        )
        version = re.search(r"version: ([\d.]+)", out.stdout + out.stderr)[1]
        run(
            "git", "clone", "--depth", "1", "--branch", f"v{version}", "--filter=blob:none",
            "--sparse", "https://github.com/ggml-org/llama.cpp", path,
        )  # fmt: skip
        run("git", "-C", path, "sparse-checkout", "set", "conversion", "gguf-py")
    return path


def build(target: Path, sources: list[Path], cmd: list) -> None:
    """Run cmd unless target is newer than its sources. OUT in cmd becomes a temporary path."""
    if target.exists() and all(target.stat().st_mtime > s.stat().st_mtime for s in sources):
        print(f"keeping {target}")
        return
    tmp = target.with_name(f"tmp-{target.name}")
    run(*(tmp if part is OUT else part for part in cmd))
    tmp.rename(target)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True, help="fused HF model dir")
    p.add_argument("--name", help="default: model dir name without -fused")
    p.add_argument("--out", type=Path, help="default: models/<name>-gguf")
    p.add_argument("--calibration", type=Path, default=ROOT / "models/calibration")
    p.add_argument("--llama-cpp", type=Path, default=ROOT / "third_party/llama.cpp")
    p.add_argument("--ctx", type=int, default=512, help="imatrix chunk size in tokens")
    p.add_argument("--chunks", type=int, default=100, help="imatrix chunks per corpus")
    p.add_argument("--sanity", action="store_true", help="only F16 and Q4_K_M")
    args = p.parse_args()
    name = args.name or args.model.resolve().name.removesuffix("-fused")
    out = args.out or ROOT / "models" / f"{name}-gguf"
    ladder = ["Q4_K_M"] if args.sanity else LADDER
    corpora = [] if args.sanity else CORPORA
    missing = [c for c in corpora if not (args.calibration / f"{c}.txt").exists()]
    if missing:
        p.error(f"no {missing} text in {args.calibration}; run make_calibration.py")
    out.mkdir(parents=True, exist_ok=True)

    f16 = out / f"{name}-f16.gguf"
    converter = llama_cpp_source(args.llama_cpp) / "convert_hf_to_gguf.py"
    uv = ["uv", "run", "--no-project", "--python", "3.12"]
    for dep in CONVERT_DEPS:
        uv += ["--with", dep]
    build(
        f16,
        list(args.model.glob("*.safetensors")),
        [*uv, "python", converter, args.model, "--outtype", "f16", "--outfile", OUT],
    )

    for qtype in ladder:
        target = out / f"{name}-{qtype.lower()}.gguf"
        build(target, [f16], ["llama-quantize", f16, OUT, qtype])

    for corpus in corpora:
        text = args.calibration / f"{corpus}.txt"
        imatrix = out / f"{name}-imatrix-{corpus}.gguf"
        build(
            imatrix,
            [f16, text],
            [
                "llama-imatrix", "-m", f16, "-f", text, "-o", OUT, "-c", args.ctx,
                "--chunks", args.chunks, "--parse-special", "--no-ppl",
            ],
        )  # fmt: skip
        for qtype in IMATRIX_TYPES:
            target = out / f"{name}-{qtype.lower()}-imat-{corpus}.gguf"
            build(target, [f16, imatrix], ["llama-quantize", "--imatrix", imatrix, f16, OUT, qtype])

    for path in sorted(out.glob("*.gguf"), key=lambda f: -f.stat().st_size):
        print(f"{path.stat().st_size / 1e9:8.3f} GB  {path.name}")


if __name__ == "__main__":
    main()
