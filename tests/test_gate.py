import json
from pathlib import Path

import pytest

from quantgate import gate, report

CONFIG = Path(__file__).parent.parent / "configs" / "gate.yaml"


def make_scores(variant="q4", baseline=True, **base_changes):
    part = {"n": 100, "json_valid": 1.0, "schema_valid": 0.99, "exact_match": 0.9,
            "critical_error_rate": 0.05}  # fmt: skip
    base = {
        "variant": "q8",
        "delta": -0.005,
        "delta_ci95": [-0.02, 0.01],
        "broke": 2,
        "fixed": 1,
        "critical_error_delta": 0.0,
        "slices": {"negation": {"n": 40, "delta": -0.025, "broke": 1, "fixed": 0}},
        **base_changes,
    }
    return {
        "variant": variant,
        "model_bytes": 1_200_000_000,
        "peak_rss_bytes": 2_000_000_000,
        "overall": part,
        "slices": {"negation": part},
        "latency": {"ttft_p50_s": 0.3, "total_p95_s": 3.0, "tokens_per_s": 30.0},
        "baseline": base if baseline else None,
    }


def run_gate(tmp_path, scores):
    path = tmp_path / "scores.json"
    path.write_text(json.dumps(scores))
    return gate.main(["--scores", str(path), "--config", str(CONFIG)])


def test_ship(tmp_path, capsys):
    assert run_gate(tmp_path, make_scores()) == 0
    assert capsys.readouterr().out.startswith("SHIP")


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"delta_ci95": [-0.05, 0.01]}, "exact_match may have dropped"),
        ({"slices": {"negation": {"n": 40, "delta": -0.2, "broke": 8, "fixed": 0}}}, "negation"),
        ({"critical_error_delta": 0.05}, "critical_error_rate"),
    ],
)
def test_block_on_baseline_rules(tmp_path, capsys, change, reason):
    assert run_gate(tmp_path, make_scores(**change)) == 1
    out = capsys.readouterr().out
    assert out.startswith("BLOCK") and reason in out
    assert out.count("fail:") == 1


def test_block_on_absolute_rules():
    scores = make_scores()
    scores["overall"]["schema_valid"] = 0.5
    scores["latency"]["total_p95_s"] = 60.0
    scores["peak_rss_bytes"] = 12_000_000_000
    failures, _ = gate.evaluate(scores, gate.load_rules(CONFIG))
    assert len(failures) == 3


def test_small_slice_and_missing_baseline_are_notes():
    rules = gate.load_rules(CONFIG)
    small = {"negation": {"n": 5, "delta": -1.0, "broke": 5, "fixed": 0}}
    failures, notes = gate.evaluate(make_scores(slices=small), rules)
    assert not failures and "n=5" in notes[0]
    failures, notes = gate.evaluate(make_scores(baseline=False), rules)
    assert not failures and "no baseline" in notes[0]


def test_config_typo_is_rejected(tmp_path):
    path = tmp_path / "gate.yaml"
    path.write_text(CONFIG.read_text().replace("max_slice_drop", "max_slice_dorp"))
    with pytest.raises(ValueError):
        gate.load_rules(path)


def test_report(tmp_path):
    results = tmp_path / "results"
    for scores in (make_scores("q8", baseline=False), make_scores("q4", delta_ci95=[-0.2, 0])):
        (results / scores["variant"]).mkdir(parents=True)
        (results / scores["variant"] / "scores.json").write_text(json.dumps(scores))
    out = results / "REPORT.md"
    args = ["--results", str(results), "--out", str(out), "--config", str(CONFIG)]
    assert report.main(args) == 0
    text = out.read_text()
    assert "SHIP (no baseline)" in text and "BLOCK" in text and "2/1 vs q8" in text
    assert "negation -2.5% (n=40)" in text
    assert (results / "pareto.png").stat().st_size > 0
