"""Score one run against gold, optionally paired with a baseline run."""

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from quantgate.schema import SLICES, Example, Extraction, Prediction, RunMeta

VITALS = ["hr", "sbp", "dbp", "rr", "spo2", "temp_c"]
FIELDS = [
    "age", "sex", "on_ventilator", "on_vasopressor", "code_status",
    *VITALS, "diagnoses", "medications",
]  # fmt: skip
CRITICAL = ["medications", "diagnoses", "code_status"]
MISSING = object()


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _scalar_ok(name: str, gold, pred) -> bool:
    if pred is MISSING:
        return False
    if gold is None or pred is None:
        return gold is pred
    if name == "temp_c":
        return _number(pred) and abs(pred - gold) <= 0.1 + 1e-9
    return type(pred) is type(gold) and pred == gold


def _counts(tp: int, n_gold: int, n_pred: int) -> dict:
    return {"tp": tp, "fp": n_pred - tp, "fn": n_gold - tp}


def _diagnoses(gold: list, pred) -> tuple[bool, dict]:
    if not isinstance(pred, list):
        return False, _counts(0, len(set(gold)), 0)
    names = {d for d in pred if isinstance(d, str)}
    junk = sum(not isinstance(d, str) for d in pred)
    counts = _counts(len(names & set(gold)), len(set(gold)), len(names) + junk)
    return counts["fp"] == counts["fn"] == 0, counts


def _med_key(med) -> tuple | None:
    if not isinstance(med, dict):
        return None
    name, dose, route = med.get("name"), med.get("dose_mg"), med.get("route")
    if not (isinstance(name, str) and _number(dose) and isinstance(route, str)):
        return None
    return name.lower().strip(), float(dose), route


def _medications(gold: list, pred) -> tuple[bool, dict]:
    wanted = list({_med_key(m.model_dump()) for m in gold})
    if not isinstance(pred, list):
        return False, _counts(0, len(wanted), 0)
    keys = [_med_key(m) for m in pred]
    found = list({k for k in keys if k})
    n_pred, tp = len(found) + keys.count(None), 0
    for name, dose, route in wanted:
        for i, (p_name, p_dose, p_route) in enumerate(found):
            close = abs(p_dose - dose) <= 0.01 * abs(dose) + 1e-9
            if (p_name, p_route) == (name, route) and close:
                found.pop(i)
                tp += 1
                break
    counts = _counts(tp, len(wanted), n_pred)
    return counts["fp"] == counts["fn"] == 0, counts


def _schema_valid(parsed: dict | None) -> bool:
    if parsed is None:
        return False
    try:
        Extraction.model_validate(parsed, strict=True)
    except ValidationError:
        return False
    return True


def score_example(gold: Extraction, parsed: dict | None) -> dict:
    """Per-field correctness and list counts. parsed None means every field is wrong."""
    body = parsed or {}
    vitals = body.get("vitals")
    vitals = vitals if isinstance(vitals, dict) else {}
    fields = {}
    for name in FIELDS[:5]:
        fields[name] = _scalar_ok(name, getattr(gold, name), body.get(name, MISSING))
    for name in VITALS:
        fields[name] = _scalar_ok(name, getattr(gold.vitals, name), vitals.get(name, MISSING))
    fields["diagnoses"], dx = _diagnoses(gold.diagnoses, body.get("diagnoses"))
    fields["medications"], meds = _medications(gold.medications, body.get("medications"))
    return {
        "json_valid": parsed is not None,
        "schema_valid": _schema_valid(parsed),
        "fields": fields,
        "exact_match": all(fields.values()),
        "critical_error": not all(fields[f] for f in CRITICAL),
        "diagnoses": dx,
        "medications": meds,
    }


def _f1(counts: list[dict]) -> float:
    tp, fp, fn = (sum(c[k] for c in counts) for k in ("tp", "fp", "fn"))
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0


def _aggregate(rows: list[dict]) -> dict:
    def rate(key):
        return float(np.mean([r[key] for r in rows]))

    per_field = {f: float(np.mean([r["fields"][f] for r in rows])) for f in FIELDS}
    return {
        "n": len(rows),
        "json_valid": rate("json_valid"),
        "schema_valid": rate("schema_valid"),
        "exact_match": rate("exact_match"),
        "field_accuracy": float(np.mean(list(per_field.values()))),
        "per_field": per_field,
        "diagnoses_f1": _f1([r["diagnoses"] for r in rows]),
        "medications_f1": _f1([r["medications"] for r in rows]),
        "critical_error_rate": rate("critical_error"),
    }


def _by_slice(examples: list[Example]) -> dict[str, list[str]]:
    present = {s for e in examples for s in e.slices}
    order = [s for s in SLICES if s in present] + sorted(present - set(SLICES))
    return {s: [e.id for e in examples if s in e.slices] for s in order}


def _latency(preds: list[Prediction]) -> dict:
    def pct(values, q):
        return float(np.percentile(values, q)) if values else None

    ttft = [p.ttft_s for p in preds]
    total = [p.total_s for p in preds]
    speeds = [p.completion_tokens / (p.total_s - p.ttft_s) for p in preds if p.total_s > p.ttft_s]
    return {
        "ttft_p50_s": pct(ttft, 50),
        "ttft_p95_s": pct(ttft, 95),
        "total_p50_s": pct(total, 50),
        "total_p95_s": pct(total, 95),
        "tokens_per_s": float(np.mean(speeds)) if speeds else None,
    }


def mcnemar_p(broke: int, fixed: int) -> float:
    """Exact two-sided McNemar test on the discordant pairs."""
    n = broke + fixed
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(broke, fixed) + 1))
    return min(1.0, 2 * tail / 2**n)


def bootstrap_ci(deltas: list[int], resamples: int = 2000, seed: int = 0) -> list[float]:
    values = np.asarray(deltas, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(values), (resamples, len(values)))
    return [float(x) for x in np.percentile(values[idx].mean(axis=1), [2.5, 97.5])]


def _flips(ids: list[str], base: dict, cand: dict) -> dict:
    broke = [i for i in ids if base[i]["exact_match"] and not cand[i]["exact_match"]]
    fixed = [i for i in ids if cand[i]["exact_match"] and not base[i]["exact_match"]]
    before = sum(base[i]["exact_match"] for i in ids) / len(ids)
    after = sum(cand[i]["exact_match"] for i in ids) / len(ids)
    return {
        "n": len(ids),
        "baseline_exact_match": before,
        "exact_match": after,
        "delta": after - before,
        "broke": len(broke),
        "fixed": len(fixed),
        "broke_ids": broke,
        "fixed_ids": fixed,
    }


def compare(examples: list[Example], base: dict, cand: dict) -> dict:
    """Paired stats (candidate minus baseline) over the ids present in `base`."""
    ids = [e.id for e in examples if e.id in base]
    if not ids:
        raise ValueError("baseline shares no ids with the data")
    out = _flips(ids, base, cand)
    out["n_shared"] = out.pop("n")
    deltas = [int(cand[i]["exact_match"]) - int(base[i]["exact_match"]) for i in ids]
    out["mcnemar_p"] = mcnemar_p(out["broke"], out["fixed"])
    out["delta_ci95"] = bootstrap_ci(deltas)
    before = sum(base[i]["critical_error"] for i in ids) / len(ids)
    after = sum(cand[i]["critical_error"] for i in ids) / len(ids)
    out["baseline_critical_error_rate"] = before
    out["critical_error_delta"] = after - before
    out["slices"] = {}
    for name, members in _by_slice(examples).items():
        shared = [i for i in members if i in base]
        if shared:
            flips = _flips(shared, base, cand)
            del flips["broke_ids"], flips["fixed_ids"]
            out["slices"][name] = flips
    return out


def _read_jsonl(path: Path, model):
    lines = path.read_text().splitlines()
    return [model.model_validate_json(line) for line in lines if line.strip()]


def _load_run(run: Path, examples: list[Example]) -> dict[str, Prediction]:
    preds = _read_jsonl(run / "preds.jsonl", Prediction)
    by_id = {p.id: p for p in preds}
    if len(by_id) != len(preds):
        raise ValueError(f"{run}: duplicate prediction ids")
    unknown = by_id.keys() - {e.id for e in examples}
    if unknown:
        raise ValueError(f"{run}: {len(unknown)} ids not in the data, e.g. {min(unknown)}")
    return by_id


def _score_all(examples: list[Example], preds: dict[str, Prediction]) -> dict[str, dict]:
    return {
        e.id: score_example(e.gold, preds[e.id].parsed if e.id in preds else None) for e in examples
    }


def score_run(data: Path, run: Path, baseline: Path | None = None) -> dict:
    examples = _read_jsonl(data, Example)
    if not examples:
        raise ValueError(f"{data}: no examples")
    meta = RunMeta.model_validate_json((run / "run.json").read_text())
    preds = _load_run(run, examples)
    rows = _score_all(examples, preds)
    # Timings from a parallel run are not valid; a solo pass in <results>/latency/ replaces them.
    solo = run.parent / "latency" / run.name
    latency_n = None
    if (solo / "run.json").exists():
        timed = list(_load_run(solo, examples).values())
        solo_meta = RunMeta.model_validate_json((solo / "run.json").read_text())
        latency = {**_latency(timed), "peak_rss_bytes": solo_meta.peak_rss_bytes}
        latency_n = len(timed)
    else:
        latency = _latency([] if "parallel run" in meta.notes else list(preds.values()))
    scores = {
        "variant": meta.variant,
        "backend": meta.backend,
        "data": str(data),
        "n": len(examples),
        "n_missing": len(examples) - len(preds),
        "constrained": meta.constrained,
        "model_bytes": meta.model_bytes,
        "peak_rss_bytes": meta.peak_rss_bytes,
        "overall": _aggregate(list(rows.values())),
        "slices": {
            name: _aggregate([rows[i] for i in ids]) for name, ids in _by_slice(examples).items()
        },
        "latency": latency,
        "latency_n": latency_n,
        "per_example": {i: r["exact_match"] for i, r in rows.items()},
        "baseline": None,
    }
    if baseline:
        base_meta = RunMeta.model_validate_json((baseline / "run.json").read_text())
        base_preds = _load_run(baseline, examples)
        base_rows = _score_all(examples, base_preds)
        base_rows = {i: r for i, r in base_rows.items() if i in base_preds}
        scores["baseline"] = {"variant": base_meta.variant, **compare(examples, base_rows, rows)}
    return scores


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="quantgate score", description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args(argv)

    scores = score_run(args.data, args.run, args.baseline)
    (args.run / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")

    o = scores["overall"]
    print(f"{scores['variant']}: n={scores['n']}")
    if scores["n_missing"]:
        print(f"WARNING: {scores['n_missing']} examples have no prediction, scored as wrong")
    print(
        f"json {o['json_valid']:.1%}  schema {o['schema_valid']:.1%}  "
        f"exact {o['exact_match']:.1%}  field {o['field_accuracy']:.1%}  "
        f"critical errors {o['critical_error_rate']:.1%}"
    )
    if b := scores["baseline"]:
        low, high = b["delta_ci95"]
        print(
            f"vs {b['variant']}: broke {b['broke']}, fixed {b['fixed']}, "
            f"delta {b['delta']:+.1%} [{low:+.1%}, {high:+.1%}], McNemar p={b['mcnemar_p']:.3g}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
