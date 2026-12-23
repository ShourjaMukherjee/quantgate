import json

import pytest

from quantgate import score
from quantgate.schema import Example, Extraction, Prediction, RunMeta

GOLD = {
    "age": 64,
    "sex": "F",
    "diagnoses": ["sepsis", "pneumonia"],
    "vitals": {"hr": 110, "sbp": 90, "dbp": 55, "rr": 24, "spo2": 91, "temp_c": 38.4},
    "medications": [
        {"name": "norepinephrine", "dose_mg": 8.0, "route": "iv"},
        {"name": "ceftriaxone", "dose_mg": 2000.0, "route": "iv"},
    ],
    "on_ventilator": False,
    "on_vasopressor": True,
    "code_status": "full",
}


def check(**changes):
    return score.score_example(Extraction.model_validate(GOLD), {**GOLD, **changes})


def test_perfect_and_order_insensitive():
    meds = [dict(m, name=f" {m['name'].upper()} ") for m in reversed(GOLD["medications"])]
    row = check(diagnoses=["pneumonia", "sepsis"], medications=meds)
    assert row["exact_match"] and row["schema_valid"] and not row["critical_error"]


def test_unparsable_is_wrong_everywhere():
    gold = Extraction.model_validate({**GOLD, "medications": [], "diagnoses": []})
    row = score.score_example(gold, None)
    assert not any(row["fields"].values())
    assert not row["json_valid"] and not row["schema_valid"] and row["critical_error"]


def test_wrong_types_scored_field_by_field():
    row = check(age="64", on_ventilator=0, diagnoses="sepsis", vitals=None)
    assert not row["schema_valid"]
    wrong = {f for f, ok in row["fields"].items() if not ok}
    assert wrong == {"age", "on_ventilator", "diagnoses", *score.VITALS}
    assert row["diagnoses"] == {"tp": 0, "fp": 0, "fn": 2}


def test_extra_keys_break_schema_only():
    row = check(comment="x")
    assert row["exact_match"] and not row["schema_valid"]


def test_null_vital_is_not_a_missing_key():
    gold = Extraction.model_validate({**GOLD, "vitals": {**GOLD["vitals"], "hr": None}})
    assert score.score_example(gold, gold.model_dump())["exact_match"]
    vitals = {k: v for k, v in GOLD["vitals"].items() if k != "hr"}
    assert not score.score_example(gold, {**GOLD, "vitals": vitals})["fields"]["hr"]


@pytest.mark.parametrize("temp,ok", [(38.5, True), (38.3, True), (38.6, False)])
def test_temp_tolerance(temp, ok):
    assert check(vitals={**GOLD["vitals"], "temp_c": temp})["fields"]["temp_c"] is ok


@pytest.mark.parametrize("dose,ok", [(2020.0, True), (1980, True), (2021.0, False)])
def test_dose_tolerance(dose, ok):
    meds = [GOLD["medications"][0], {"name": "ceftriaxone", "dose_mg": dose, "route": "iv"}]
    row = check(medications=meds)
    assert row["fields"]["medications"] is ok and row["critical_error"] is not ok


def test_malformed_and_extra_meds_are_false_positives():
    row = check(medications=[*GOLD["medications"], {"name": "heparin"}])
    assert row["medications"] == {"tp": 2, "fp": 1, "fn": 0}
    assert not row["fields"]["medications"]


@pytest.mark.parametrize(
    "broke,fixed,p",
    [(0, 0, 1.0), (5, 0, 0.0625), (10, 2, 158 / 4096), (3, 3, 1.0), (1, 9, 22 / 1024)],
)
def test_mcnemar(broke, fixed, p):
    assert score.mcnemar_p(broke, fixed) == pytest.approx(p)


def write_run(path, parsed_by_id, variant):
    path.mkdir()
    preds = [
        Prediction(
            id=i, raw="", parsed=p, ttft_s=0.5, total_s=2.5, prompt_tokens=9, completion_tokens=40
        )
        for i, p in parsed_by_id.items()
    ]
    (path / "preds.jsonl").write_text("".join(p.model_dump_json() + "\n" for p in preds))
    meta = RunMeta(
        variant=variant, backend="mlx", model_path="m", model_bytes=10, constrained=False,
        peak_rss_bytes=20, n_examples=len(preds), wall_s=1.0,
    )  # fmt: skip
    (path / "run.json").write_text(meta.model_dump_json())


def test_main_slices_latency_and_flips(tmp_path):
    slices = {"a": ["negation", "long_input"], "b": ["negation"], "c": ["plain"]}
    data = tmp_path / "test.jsonl"
    data.write_text(
        "".join(
            Example(id=i, note="n", gold=GOLD, slices=s).model_dump_json() + "\n"
            for i, s in slices.items()
        )
    )
    bad = {**GOLD, "code_status": "dnr"}
    write_run(tmp_path / "base", {"a": GOLD, "b": bad, "c": GOLD}, "base")
    write_run(tmp_path / "cand", {"a": bad, "b": GOLD, "c": GOLD}, "cand")

    args = ["--data", str(data), "--run", str(tmp_path / "cand")]
    assert score.main([*args, "--baseline", str(tmp_path / "base")]) == 0
    out = json.loads((tmp_path / "cand" / "scores.json").read_text())

    assert out["per_example"] == {"a": False, "b": True, "c": True}
    assert {s: v["n"] for s, v in out["slices"].items()} == {
        "plain": 1, "negation": 2, "long_input": 1,
    }  # fmt: skip
    assert out["slices"]["negation"]["exact_match"] == 0.5
    assert out["latency"]["tokens_per_s"] == pytest.approx(20.0)
    base = out["baseline"]
    assert (base["broke_ids"], base["fixed_ids"], base["delta"]) == (["a"], ["b"], 0)
    assert base["slices"]["negation"]["delta"] == 0
    assert base["slices"]["long_input"]["delta"] == -1
    assert base["delta_ci95"][0] < 0 < base["delta_ci95"][1]


def test_missing_prediction_counts_as_wrong(tmp_path):
    data = tmp_path / "test.jsonl"
    data.write_text(
        "".join(
            Example(id=i, note="n", gold=GOLD, slices=["plain"]).model_dump_json() + "\n"
            for i in "ab"
        )
    )
    write_run(tmp_path / "run", {"a": GOLD}, "v")
    out = score.score_run(data, tmp_path / "run")
    assert (out["n_missing"], out["overall"]["exact_match"]) == (1, 0.5)
