"""Two checks on stored results, no model run.

1. Paired comparison between any two variants (which notes flip).
2. Repair adapter score, split by whether the note uses a phrasing the training set never has.

uv run python scripts/ablate_stored.py
"""

import json
import re
from pathlib import Path

from quantgate.schema import Example
from quantgate.score import _load_run, _read_jsonl, _score_all, bootstrap_ci, mcnemar_p

RESULTS = Path("results")
PAIRS = [
    ("ft-q2_k-imat-domain", "ft-q2_k-imat-domain-repair"),
    ("ft-q2_k-imat-domain", "ft-iq3_xxs-imat-domain"),
    ("ft-q2_k-imat-generic", "ft-q2_k-imat-domain"),
    ("ft-iq3_xxs-imat-domain", "ft-q3_k_m"),
    ("ft-q3_k_m", "ft-q3_k_m-imat-domain"),
    ("ft-q2_k-imat-domain", "ablation/mix-a"),
    ("ft-iq3_xxs-imat-domain", "ablation/mix-a"),
    ("ablation/mix-a", "ft-q3_k_m-imat-domain"),
    ("ablation/mix-b", "ablation/mix-a"),
    ("ft-q2_k-imat-domain", "ablation/nogram-q2_k-imat-domain"),
]
# Phrasings the test generator has and the training generator does not.
UNSEEN = {
    "route_first": re.compile(
        r"\b(?:IV|PO|SC|SQ|subQ|IM|inh|neb) [A-Za-z][A-Za-z-]+ [\d.]+ ?(?:mg|g|mcg)\b"
    ),
    "micu_header": re.compile(r"^MICU admit: [MF], \d+ yrs"),
}


def pairs(examples):
    ids = [e.id for e in examples]
    print(
        "| A | B | A | B | B fixed | B broke | delta (95% CI) | p |\n|---|---|---|---|---|---|---|---|"
    )
    for a, b in PAIRS:
        ea, eb = (
            json.loads((RESULTS / v / "scores.json").read_text())["per_example"] for v in (a, b)
        )
        fixed = sum(eb[i] and not ea[i] for i in ids)
        broke = sum(ea[i] and not eb[i] for i in ids)
        lo, hi = bootstrap_ci([int(eb[i]) - int(ea[i]) for i in ids])
        acc = lambda e: f"{100 * sum(e[i] for i in ids) / len(ids):.1f}%"
        print(
            f"| {a} | {b} | {acc(ea)} | {acc(eb)} | {fixed} | {broke} "
            f"| {100 * (fixed - broke) / len(ids):+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] "
            f"| {mcnemar_p(broke, fixed):.2g} |"
        )


def phrasing_split(examples, train):
    for name, rx in UNSEEN.items():
        n_train = sum(bool(rx.search(e.note)) for e in train)
        n_test = sum(bool(rx.search(e.note)) for e in examples)
        print(f"{name}: {n_test}/{len(examples)} test notes, {n_train}/{len(train)} train notes")
    groups = {"seen phrasings only": [], "has unseen phrasing": []}
    for e in examples:
        unseen = any(rx.search(e.note) for rx in UNSEEN.values())
        groups["has unseen phrasing" if unseen else "seen phrasings only"].append(e)
    variants = ["ft-f16", "ft-q2_k-imat-domain", "ft-q2_k-imat-domain-repair"]
    scores = {v: _score_all(examples, _load_run(RESULTS / v, examples)) for v in variants}
    print("\n| notes | n | metric | " + " | ".join(variants) + " |\n|---|---|---|---|---|---|")
    metrics = {
        "exact match": lambda s: s["exact_match"],
        "medications right": lambda s: s["fields"]["medications"],
        "sex right": lambda s: s["fields"]["sex"],
        "critical error": lambda s: s["critical_error"],
    }
    for group, members in groups.items():
        for metric, get in metrics.items():
            cells = [
                f"{100 * sum(get(scores[v][e.id]) for e in members) / len(members):.1f}%"
                for v in variants
            ]
            print(f"| {group} | {len(members)} | {metric} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    test = _read_jsonl(Path("data/test200.jsonl"), Example)
    pairs(test)
    print()
    phrasing_split(test, _read_jsonl(Path("data/train.jsonl"), Example))
