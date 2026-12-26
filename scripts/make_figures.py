"""Pictures for docs/QUANTIZATION.md, drawn from the real weights.

uv run --with gguf python scripts/make_figures.py
Needs the F16 and Q2_K files in models/qwen3-1.7b-gguf/.
"""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from gguf import GGUFReader

GGUF = Path("models/qwen3-1.7b-gguf")
OUT = Path("docs/img")
INK, GREY, RED, BLUE = "#222222", "#b8b8b8", "#d1495b", "#2e6f9e"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})


def tensor(reader, name):
    return next(t for t in reader.tensors if t.name == name)


def quantize(block, bits):
    """Simplest version of the idea: slots evenly spaced between the block's min and max."""
    levels = 2**bits - 1
    offset, scale = block.min(), (block.max() - block.min()) / levels
    codes = np.round((block - offset) / scale).astype(int)
    return codes, scale, offset, codes * scale + offset


def fig_snap(block):
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True)
    for ax, bits in zip(axes, (4, 2)):
        _, scale, offset, restored = quantize(block, bits)
        slots = offset + scale * np.arange(2**bits)
        ax.vlines(slots, -0.25, 0.25, color=GREY, lw=2)
        for w, r in zip(block, restored):
            ax.annotate(
                "",
                xy=(r, 0),
                xytext=(w, 0.75),
                arrowprops={"arrowstyle": "-", "color": RED, "lw": 1},
            )
        ax.plot(block, np.full_like(block, 0.75), "o", color=INK, ms=7)
        ax.plot(restored, np.zeros_like(block), "o", color=RED, ms=7)
        ax.set_ylim(-0.6, 1.25)
        ax.set_yticks([0, 0.75], ["stored", "real"])
        ax.set_title(f"{bits} bits per weight: {2**bits} slots", loc="left")
        ax.spines["left"].set_visible(False)
    axes[1].set_xlabel("weight value (16 real weights from one layer)")
    fig.tight_layout()
    fig.savefig(OUT / "snap.png", dpi=160)


def fig_error(weights):
    blocks = weights[: len(weights) // 16 * 16].reshape(-1, 16)
    bits = [8, 6, 4, 3, 2]
    moved = []
    for b in bits:
        levels = 2**b - 1
        lo, hi = blocks.min(1, keepdims=True), blocks.max(1, keepdims=True)
        scale = (hi - lo) / levels
        restored = np.round((blocks - lo) / scale) * scale + lo
        moved.append(100 * np.linalg.norm(restored - blocks) / np.linalg.norm(blocks))
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar([f"{b}-bit\n{2**b} slots" for b in bits], moved, color=[BLUE] * 3 + [RED] * 2)
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_ylabel("how far the weights move (%)")
    ax.set_title("Each bit you remove doubles the rounding error", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "error.png", dpi=160)
    return dict(zip(bits, moved))


def fig_bits(reader):
    """What a file called Q2_K is made of."""
    groups = {
        "token_embd": "word table (embeddings)",
        "attn_v": "attn\nv, out",
        "attn_output": "attn\nv, out",
        "ffn_down": "MLP down",
        "attn_q": "attn\nq, k",
        "attn_k": "attn\nq, k",
        "ffn_up": "MLP up, gate",
        "ffn_gate": "MLP up, gate",
    }
    size, kind = defaultdict(int), {}
    for t in reader.tensors:
        if "norm" in t.name:
            continue
        label = next((v for k, v in groups.items() if k in t.name), None)
        if label:
            size[label] += t.n_bytes
            kind[label] = t.tensor_type.name
    order = list(dict.fromkeys(groups.values()))
    total = sum(size.values())
    fig, ax = plt.subplots(figsize=(10, 2.6))
    left = 0
    colors = {"Q6_K": BLUE, "Q3_K": "#e9a03b", "Q2_K": RED}
    for label in order:
        share = 100 * size[label] / total
        ax.barh(0, share, left=left, color=colors.get(kind[label], GREY), edgecolor="white", lw=2)
        ax.text(
            left + share / 2,
            0,
            f"{label}\n{kind[label][1]}-bit\n{share:.0f}% of file",
            ha="center",
            va="center",
            color="white",
            fontsize=10,
        )
        left += share
    ax.set_xlim(0, 100)
    ax.set_axis_off()
    two = sum(size[k] for k in order if kind[k] == "Q2_K") / total
    ax.set_title(f'Inside the "2-bit" file: only {100 * two:.0f}% of it is 2-bit', loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "inside_q2k.png", dpi=160)
    return {k: (kind[k], round(100 * size[k] / total)) for k in order}


def fig_score():
    rows = [
        ("16-bit", "ft-f16", BLUE),
        ("4-bit", "ft-q4_k_m", BLUE),
        ("3-bit", "ft-q3_k_m", RED),
        ("2-bit", "ft-q2_k", RED),
        ("2-bit +\nimportance matrix", "ft-q2_k-imat-domain", "#e9a03b"),
    ]
    scores = [
        100 * json.loads(Path(f"results/{v}/scores.json").read_text())["overall"]["exact_match"]
        for _, v, _ in rows
    ]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar([r[0] for r in rows], scores, color=[r[2] for r in rows])
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_ylim(0, 85)
    ax.set_ylabel("notes fully correct (%)")
    ax.set_title("What the rounding did to my model (200 test notes)", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "score.png", dpi=160)


def fig_ablation():
    """One part at 2-bit, the rest at 4-bit."""
    rows = [
        ("nothing\n(all 4-bit)", "q4-control"),
        ("attention\nq, k", "q4-attn_qk-q2"),
        ("word table", "q4-embd-q2"),
        ("attention\nv, out", "q4-attn_vo-q2"),
        ("MLP\ndown", "q4-ffn_down-q2"),
        ("MLP\nup, gate", "q4-ffn_upgate-q2"),
    ]
    runs = [json.loads(Path(f"results/ablation/{v}/scores.json").read_text()) for _, v in rows]
    scores = [100 * r["overall"]["exact_match"] for r in runs]
    saved = [(runs[0]["model_bytes"] - r["model_bytes"]) / 1e6 for r in runs]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bars = ax.bar([r[0] for r in rows], scores, color=[BLUE] + [RED] * 5)
    labels = [f"{s:.1f}%" + (f"\nsaves {m:.0f} MB" if m else "") for s, m in zip(scores, saved)]
    ax.bar_label(bars, labels=labels, padding=3, fontsize=10)
    ax.set_ylim(0, 90)
    ax.set_ylabel("notes fully correct (%)")
    ax.set_title("Squeeze one part to 2-bit, keep the rest at 4-bit", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "ablation.png", dpi=160)


def fig_mix():
    rows = [
        ("llama.cpp Q2_K", "ft-q2_k-imat-domain", GREY),
        ("llama.cpp IQ3_XXS", "ft-iq3_xxs-imat-domain", GREY),
        ("my mix", "ablation/mix-a", BLUE),
    ]
    runs = [json.loads(Path(f"results/{v}/scores.json").read_text()) for _, v, _ in rows]
    scores = [100 * r["overall"]["exact_match"] for r in runs]
    fig, ax = plt.subplots(figsize=(7, 4))
    names = [f"{n}\n{r['model_bytes'] / 1e9:.2f} GB" for (n, _, _), r in zip(rows, runs)]
    bars = ax.bar(names, scores, color=[r[2] for r in rows])
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.axhline(72.5, color=INK, ls="--", lw=1)
    ax.text(2.45, 73.5, "16-bit, 3.45 GB", ha="right")
    ax.set_ylim(0, 85)
    ax.set_ylabel("notes fully correct (%)")
    ax.set_title("Same file size, different place for the bits", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "mix.png", dpi=160)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f16 = GGUFReader(GGUF / "qwen3-1.7b-f16.gguf")
    weights = np.asarray(tensor(f16, "blk.0.attn_q.weight").data, dtype=np.float32).ravel()
    block = weights[:16]
    fig_snap(block)
    for bits in (4, 2):
        codes, scale, offset, restored = quantize(block, bits)
        print(f"{bits}-bit: scale {scale:.5f}, offset {offset:.5f}")
        for w, c, r in list(zip(block, codes, restored))[:6]:
            print(f"  {w:+.5f} -> code {c:2d} -> {r:+.5f}")
    print(fig_error(weights[:2_000_000]))
    fig_score()
    fig_ablation()
    fig_mix()
    print(fig_bits(GGUFReader(GGUF / "qwen3-1.7b-q2_k-imat-domain.gguf")))


if __name__ == "__main__":
    main()
