"""One markdown table and a Pareto plot over every results/*/scores.json."""

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quantgate.gate import evaluate, load_rules
from quantgate.schema import SLICES

HEADER = [
    "variant", "size GB", "peak mem GB", "json valid", "schema valid", "exact match",
    "critical errors", "broke/fixed", "worst slice", "TTFT p50 s", "total p95 s", "tok/s", "gate",
]  # fmt: skip
INK, MUTED, GRID, MARK, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#fcfcfb"


def _num(value: float | None, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(cells) + " |" for cells in lines)


def _worst_slice(base: dict | None) -> str:
    if not base or not base["slices"]:
        return "-"
    name, s = min(base["slices"].items(), key=lambda item: item[1]["delta"])
    if s["delta"] >= 0:
        return "none dropped"
    return f"{name} -{-s['delta']:.1%} (n={s['n']})"


def _verdict(scores: dict, rules: dict | None) -> str:
    if rules is None:
        return "-"
    failures, _ = evaluate(scores, rules)
    verdict = "BLOCK" if failures else "SHIP"
    return verdict if scores["baseline"] else f"{verdict} (no baseline)"


def _row(scores: dict, rules: dict | None) -> list[str]:
    o, lat, base = scores["overall"], scores["latency"], scores["baseline"]
    flips = f"{base['broke']}/{base['fixed']} vs {base['variant']}" if base else "-"
    return [
        scores["variant"],
        f"{scores['model_bytes'] / 1e9:.2f}",
        f"{scores['peak_rss_bytes'] / 1e9:.2f}",
        f"{o['json_valid']:.1%}",
        f"{o['schema_valid']:.1%}",
        f"{o['exact_match']:.1%}",
        f"{o['critical_error_rate']:.1%}",
        flips,
        _worst_slice(base),
        _num(lat["ttft_p50_s"], ".2f"),
        _num(lat["total_p95_s"], ".2f"),
        _num(lat["tokens_per_s"], ".1f"),
        _verdict(scores, rules),
    ]


def _slice_table(runs: list[dict]) -> str:
    present = {name for r in runs for name in r["slices"]}
    names = [s for s in SLICES if s in present] + sorted(present - set(SLICES))
    rows = []
    for r in runs:
        cells = [r["slices"].get(name) for name in names]
        rows.append(
            [r["variant"]] + [f"{c['exact_match']:.1%} ({c['n']})" if c else "-" for c in cells]
        )
    return _table(["variant", *names], rows)


def _latency_table(runs: list[dict]) -> str:
    timed = [r for r in runs if r.get("latency_n")]
    if not timed:
        return ""
    header = ["variant", "n", "TTFT p50 s", "total p95 s", "tok/s", "peak mem GB"]
    rows = []
    for r in timed:
        lat = r["latency"]
        rows.append(
            [
                r["variant"],
                str(r["latency_n"]),
                _num(lat["ttft_p50_s"], ".2f"),
                _num(lat["total_p95_s"], ".2f"),
                _num(lat["tokens_per_s"], ".1f"),
                f"{lat['peak_rss_bytes'] / 1e9:.2f}",
            ]
        )
    return (
        "\n\n## Latency (each variant alone, first n test notes)\n\n"
        "Timing columns here and in the main table come from this pass. Accuracy runs that ran "
        "in parallel have no valid timings.\n\n" + _table(header, rows)
    )


def _plot(runs: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, facecolor=SURFACE)
    panels = [
        ("Model size (GB)", [r["model_bytes"] / 1e9 for r in runs]),
        ("Generation speed (tokens/s)", [r["latency"]["tokens_per_s"] for r in runs]),
    ]
    for ax, (label, xs) in zip(axes, panels, strict=True):
        ax.set_facecolor(SURFACE)
        for x, run in zip(xs, runs, strict=True):
            if x is None:
                continue
            y = run["overall"]["exact_match"] * 100
            ax.scatter(x, y, s=64, color=MARK, edgecolor=SURFACE, linewidth=2, zorder=3)
            ax.annotate(
                run["variant"], (x, y), xytext=(6, 4), textcoords="offset points",
                fontsize=8, color=INK,
            )  # fmt: skip
        ax.set_xlabel(label, color=MUTED)
        ax.grid(color=GRID, linewidth=0.8)
        ax.tick_params(colors=MUTED, length=0)
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
        ax.margins(x=0.2, y=0.15)
    axes[0].set_ylabel("Exact match (%)", color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="quantgate report", description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/REPORT.md"))
    parser.add_argument("--config", type=Path, default=Path("configs/gate.yaml"))
    args = parser.parse_args(argv)

    runs = [json.loads(p.read_text()) for p in sorted(args.results.glob("*/scores.json"))]
    if not runs:
        print(f"no scores.json under {args.results}")
        return 1
    runs.sort(key=lambda r: (-r["model_bytes"], r["variant"]))
    rules = load_rules(args.config) if args.config.exists() else None

    args.out.parent.mkdir(parents=True, exist_ok=True)
    plot = args.results / "pareto.png"
    _plot(runs, plot)
    args.out.write_text(
        "# Results\n\n"
        + _table(HEADER, [_row(r, rules) for r in runs])
        + "\n\n## Exact match by slice (n)\n\n"
        + _slice_table(runs)
        + _latency_table(runs)
        + f"\n\n![Pareto]({os.path.relpath(plot, args.out.parent)})\n"
    )
    print(f"wrote {args.out} and {plot} ({len(runs)} variants)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
