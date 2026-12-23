"""mlx-lm LoRA adapter -> GGUF adapter that llama-server can load with --lora.

Run: uv run --no-project --with gguf --with safetensors --with numpy \
       python scripts/mlx_lora_to_gguf.py adapters/NAME out.gguf
"""

import argparse
import json
from pathlib import Path

import gguf
import numpy as np
from safetensors.numpy import load_file

NAMES = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("adapter", type=Path, help="dir with adapters.safetensors, adapter_config.json")
    p.add_argument("out", type=Path)
    p.add_argument("--arch", default="qwen3")
    args = p.parse_args()

    params = json.loads((args.adapter / "adapter_config.json").read_text())["lora_parameters"]
    tensors = load_file(args.adapter / "adapters.safetensors")
    writer = gguf.GGUFWriter(args.out, args.arch)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    # mlx adds scale * B A; llama.cpp adds (alpha / rank) * B A.
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, params["scale"] * params["rank"])

    for key in sorted(k for k in tensors if k.endswith(".lora_a")):
        _, _, block, module = key.removesuffix(".lora_a").split(".", 3)
        base = f"blk.{block}.{NAMES[module]}.weight"
        # mlx stores A as (in, rank) and B as (rank, out); llama.cpp wants the torch layout.
        a = tensors[key].T.astype(np.float32)
        b = tensors[key.replace(".lora_a", ".lora_b")].T.astype(np.float32)
        writer.add_tensor(f"{base}.lora_a", np.ascontiguousarray(a))
        writer.add_tensor(f"{base}.lora_b", np.ascontiguousarray(b))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"{args.out}: {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
