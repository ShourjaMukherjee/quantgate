"""Turn a scores.json into SHIP or BLOCK."""

import argparse
import json
from pathlib import Path

import yaml

RULES = {
    "min_schema_valid",
    "max_exact_match_drop",
    "max_slice_drop",
    "min_slice_n",
    "max_critical_error_increase",
    "max_total_p95_s",
    "max_peak_memory_gb",
}
EPS = 1e-9


def load_rules(path: Path) -> dict:
    rules = yaml.safe_load(path.read_text())
    if not isinstance(rules, dict) or set(rules) != RULES:
        raise ValueError(f"{path}: expected exactly these keys: {', '.join(sorted(RULES))}")
    return rules


def evaluate(scores: dict, rules: dict) -> tuple[list[str], list[str]]:
    """Return (failures, notes). No failures means SHIP."""
    failures, notes = [], []

    valid = scores["overall"]["schema_valid"]
    if valid < rules["min_schema_valid"] - EPS:
        failures.append(f"schema_valid {valid:.1%} < {rules['min_schema_valid']:.1%}")

    p95 = scores["latency"]["total_p95_s"]
    if p95 is None:
        failures.append("total p95 latency unknown: no predictions")
    elif p95 > rules["max_total_p95_s"] + EPS:
        failures.append(f"total p95 {p95:.2f}s > {rules['max_total_p95_s']:.2f}s")

    memory = scores["peak_rss_bytes"] / 1e9
    if memory > rules["max_peak_memory_gb"] + EPS:
        failures.append(f"peak memory {memory:.2f} GB > {rules['max_peak_memory_gb']:.2f} GB")

    base = scores.get("baseline")
    if not base:
        notes.append("no baseline: exact-match, slice and critical-error drop rules skipped")
        return failures, notes

    worst = -base["delta_ci95"][0]
    if worst > rules["max_exact_match_drop"] + EPS:
        failures.append(
            f"exact_match may have dropped {worst:.1%} (95% CI bound, point "
            f"{-base['delta']:+.1%}) > {rules['max_exact_match_drop']:.1%}"
        )

    for name, s in base["slices"].items():
        if s["n"] < rules["min_slice_n"]:
            notes.append(f"slice {name} skipped: n={s['n']} < {rules['min_slice_n']}")
        elif -s["delta"] > rules["max_slice_drop"] + EPS:
            failures.append(
                f"slice {name} dropped {-s['delta']:.1%} (n={s['n']}, broke {s['broke']}, "
                f"fixed {s['fixed']}) > {rules['max_slice_drop']:.1%}"
            )

    increase = base["critical_error_delta"]
    if increase > rules["max_critical_error_increase"] + EPS:
        failures.append(
            f"critical_error_rate rose {increase:.1%} > {rules['max_critical_error_increase']:.1%}"
        )
    return failures, notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="quantgate gate", description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/gate.yaml"))
    args = parser.parse_args(argv)

    scores = json.loads(args.scores.read_text())
    failures, notes = evaluate(scores, load_rules(args.config))
    print(f"{'BLOCK' if failures else 'SHIP'} {scores['variant']}")
    for reason in failures:
        print(f"  fail: {reason}")
    for note in notes:
        print(f"  note: {note}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
