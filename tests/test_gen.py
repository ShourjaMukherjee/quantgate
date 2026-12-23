import re
from collections import Counter

import pytest

from quantgate.gen import DRUGS, DX, FILLER, generate, main
from quantgate.schema import SLICES, Example

TEST = generate(700, 0, "test")
TRAIN = generate(700, 1, "train")
ALL = TEST + TRAIN


def mentioned(note):
    found = set()
    for dx, (full, short) in DX.items():
        if any(re.search(rf"\b{re.escape(t)}\b", note, re.IGNORECASE) for t in full) or any(
            re.search(rf"\b{re.escape(t)}\b", note) for t in short
        ):
            found.add(dx)
    return found


def with_slice(name):
    return [e for e in ALL if name in e.slices]


def test_examples_validate():
    for e in ALL:
        assert Example.model_validate_json(e.model_dump_json()) == e
        assert set(e.slices) <= set(SLICES) and 1 <= len(e.slices) <= 2
        assert "plain" not in e.slices or e.slices == ["plain"]


def test_determinism_and_seeds():
    assert generate(50, 3, "test") == generate(50, 3, "test")
    a, b = generate(50, 3, "test"), generate(50, 4, "test")
    assert not {e.note for e in a} & {e.note for e in b}
    assert [e.gold for e in a] != [e.gold for e in b]


def test_slices_present_and_balanced():
    counts = Counter(s for e in TEST for s in e.slices)
    assert set(counts) == set(SLICES)
    assert max(counts.values()) - min(counts.values()) <= 3


def test_every_gold_diagnosis_is_written():
    for e in ALL:
        assert set(e.gold.diagnoses) <= mentioned(e.note), e.note


@pytest.mark.parametrize("trap", ["negation", "family_history"])
def test_distractor_diagnosis_in_note_not_in_gold(trap):
    for e in with_slice(trap):
        assert mentioned(e.note) - set(e.gold.diagnoses), e.note


def test_no_stray_diagnoses():
    for e in ALL:
        if not {"negation", "family_history"} & set(e.slices):
            assert mentioned(e.note) == set(e.gold.diagnoses), e.note


def test_unit_conversion():
    for e in with_slice("unit_convert"):
        temps = [float(x) for x in re.findall(r"(\d+\.\d) ?(?:deg )?F\b", e.note)]
        assert e.gold.vitals.temp_c in [round((f - 32) * 5 / 9, 1) for f in temps], e.note
        doses = {m.dose_mg for m in e.gold.medications}
        for value, unit in re.findall(r"\b([\d.]+) (g|mcg)\b", e.note):
            assert round(float(value) * (1000 if unit == "g" else 0.001), 4) in doses, e.note
        for m in e.gold.medications:
            assert not (m.dose_mg >= 500 or m.dose_mg < 1) or f"{m.dose_mg:g} mg" not in e.note


def test_no_unit_trap_elsewhere():
    for e in ALL:
        if "unit_convert" not in e.slices:
            assert not re.search(r"\d\.\d ?(deg )?F\b|\d (g|mcg)\b", e.note), e.note


def test_stale_keeps_current_value():
    for e in with_slice("stale_value"):
        assert re.search(r"on arrival|overnight\)|->|at admission|earlier", e.note)
        assert e.gold.vitals.hr is None or str(e.gold.vitals.hr) in e.note


def test_medication_names_are_written():
    for e in ALL:
        for m in e.gold.medications:
            name = DRUGS[m.name][2] if "abbreviation" in e.slices else m.name
            assert name in e.note


def test_long_input():
    assert all(len(e.note.split()) > 600 for e in with_slice("long_input"))
    assert all(len(e.note.split()) < 200 for e in ALL if "long_input" not in e.slices)


def test_filler_is_neutral():
    for sentence in (s for group in FILLER for s in group):
        assert not mentioned(sentence) and not re.search(r"\d", sentence)
        assert not any(name in sentence for name in DRUGS)


def test_train_and_test_do_not_overlap():
    assert not {e.note for e in TEST} & {e.note for e in TRAIN}
    assert not {e.note for e in generate(100, 0, "train")} & {e.note for e in TEST}
    held_out = FILLER[2]
    assert any(s in e.note for e in TEST for s in held_out)
    assert not any(s in e.note for e in TRAIN for s in held_out)


def test_cli(tmp_path):
    out = tmp_path / "sub" / "x.jsonl"
    main(["--n", "5", "--seed", "2", "--split", "train", "--out", str(out)])
    lines = out.read_text().splitlines()
    assert [Example.model_validate_json(x) for x in lines] == generate(5, 2, "train")
