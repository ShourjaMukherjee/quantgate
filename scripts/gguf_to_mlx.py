"""Quantized GGUF -> float MLX model holding exactly the rounded weights.

Training a LoRA on this model trains against what the quantized file computes,
so the adapter can be loaded on top of that file afterwards.

Run: uv run --with mlx-lm==0.32.2 --with gguf python scripts/gguf_to_mlx.py \
       models/x-q2_k.gguf --template models/qwen3-1.7b-fused --out models/x-q2_k-mlx
"""

import argparse
import json
import shutil
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np
from gguf import GGMLQuantizationType, GGUFReader, quants

BLOCK = {
    "input_layernorm": "attn_norm",
    "post_attention_layernorm": "ffn_norm",
    "self_attn.q_norm": "attn_q_norm",
    "self_attn.k_norm": "attn_k_norm",
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}
TOP = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight"}
FLOATS = (GGMLQuantizationType.F32, GGMLQuantizationType.F16, GGMLQuantizationType.BF16)


def gguf_name(key: str) -> str:
    if key in TOP:
        return TOP[key]
    _, _, block, module = key.removesuffix(".weight").split(".", 3)
    return f"blk.{block}.{BLOCK[module]}.weight"


def shapes(path: Path) -> dict[str, list[int]]:
    with path.open("rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    return {k: v["shape"] for k, v in header.items() if k != "__metadata__"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gguf", type=Path)
    p.add_argument("--template", type=Path, required=True, help="MLX model dir of the same model")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    source = {t.name: t for t in GGUFReader(args.gguf).tensors}
    reference = mx.load(str(args.template / "model.safetensors"))
    weights, error = {}, {}
    for key, shape in shapes(args.template / "model.safetensors").items():
        tensor = source[gguf_name(key)]
        if tensor.tensor_type in FLOATS:
            data = np.asarray(tensor.data, dtype=np.float32)
        else:
            data = quants.dequantize(tensor.data, tensor.tensor_type)
        data = data.squeeze()  # the reader pads some tensors with leading 1-dims
        if list(data.shape) != shape:
            raise ValueError(f"{key}: {data.shape} in GGUF, {shape} in template")
        weights[key] = mx.array(data).astype(mx.bfloat16)
        # How far the rounding moved this tensor, relative to its size.
        ref = reference[key].astype(mx.float32)
        rel = mx.linalg.norm(weights[key].astype(mx.float32) - ref) / mx.linalg.norm(ref)
        kind = f"{key.rsplit('.', 2)[-2]} {tensor.tensor_type.name}"
        error.setdefault(kind, []).append(rel.item())
        mx.eval(weights[key])

    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.template.iterdir():
        if path.is_file() and not path.name.startswith(("model.safetensors", ".")):
            shutil.copyfile(path, args.out / path.name)
    mx.save_safetensors(str(args.out / "model.safetensors"), weights, metadata={"format": "mlx"})
    print("relative error against the template, mean per tensor kind:")
    for kind, values in sorted(error.items()):
        print(f"  {kind:24s} {np.mean(values):.3f}  (n={len(values)})")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
