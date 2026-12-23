"""Synthetic ICU notes: sample the gold Extraction first, then render the note from it."""

import argparse
import random
from pathlib import Path

from quantgate.schema import DIAGNOSES, SLICES, Example, Extraction

# Every phrasing table is (shared, train-only, test-only) so test has unseen surface forms.
HEADER = (
    ["{age}{sex}", "{age} y/o {word}", "{age}-year-old {word}"],
    ["{age} yo {sex}, ICU day {day}", "ICU progress note. {age} {word}"],
    ["Pt is a {age} yo {sex}", "{word}, age {age}", "MICU admit: {sex}, {age} yrs"],
)
DX_LINE = (
    ["Active problems: {x}.", "A/P: {x}.", "Assessment: {x}."],
    ["Admitted with {x}.", "Problem list: {x}."],
    ["Being managed for {x}.", "Dx this admission: {x}.", "Current issues are {x}."],
)
NEGATION = (
    ["No evidence of {x}.", "{x} ruled out."],
    ["No {x}.", "Workup negative for {x}.", "r/o {x}: negative."],
    ["{x} was considered and has been excluded.", "Findings not consistent with {x}.",
     "Does not have {x}."],
)  # fmt: skip
FAMILY = (
    ["FHx: {rel} with {x}.", "Family history: {x} ({rel})."],
    ["{rel} had {x}.", "FH notable for {x} in {rel}."],
    ["Pt's {rel} was treated for {x}.", "Strong hx of {x} on {rel}'s side."],
)
NO_FAMILY = (["FHx: noncontributory."], ["FH: unremarkable."], ["Family hx: nothing relevant."])
STALE = (
    ["{k} {old} on arrival, now {new}"],
    ["{k} {new} (was {old} overnight)", "{k} {old} -> {new}"],
    ["{k} now {new}, from {old} at admission", "earlier {k} {old}; currently {new}"],
)
VENT = {
    True: (
        ["Intubated, AC/VC.", "Remains on mechanical ventilation."],
        ["Vented, AC/VC, PEEP 8, FiO2 40%."],
        ["ETT in place, on PRVC.", "Failed SBT, stays on the ventilator."],
    ),
    False: (
        ["On RA.", "On 2L NC.", "Extubated yesterday, now on NC."],
        ["Breathing comfortably without vent support."],
        ["Liberated from the vent this AM, tolerating HFNC.", "Not intubated; on face mask."],
    ),
}
# Vasopressors appear only as text, never as Medication: infusion rates have no mg-per-dose value.
PRESSOR = {
    True: (
        ["On {p} infusion.", "{p} gtt, titrating to MAP > 65."],
        ["Requiring {p} for MAP support."],
        ["Still {p}-dependent.", "{p} drip continues."],
    ),
    False: (
        ["No pressors.", "No vasopressor requirement."],
        ["Hemodynamically stable off pressors."],
        ["Pressors weaned off yesterday.", "MAP holding without vasoactive support."],
    ),
}
CODE = {
    "full": (["Full code."], ["Code: Full."], ["Code status FULL, confirmed w/ family."]),
    "dnr": (["Code: DNR."], ["DNR, OK to intubate."], ["No CPR (DNR); intubation acceptable."]),
    "dni": (["Code: DNI."], ["DNI, CPR OK."], ["Do not intubate; CPR acceptable."]),
    "dnr_dni": (["Code: DNR/DNI."], ["DNR and DNI."], ["No CPR, no intubation (DNR/DNI)."]),
}

# diagnosis -> (spelled-out phrasings, abbreviations)
DX = {
    "sepsis": (["sepsis"], []),
    "pneumonia": (["pneumonia"], ["PNA", "CAP"]),
    "ards": (["acute respiratory distress syndrome"], ["ARDS"]),
    "acute kidney injury": (["acute kidney injury"], ["AKI"]),
    "diabetic ketoacidosis": (["diabetic ketoacidosis"], ["DKA"]),
    "copd exacerbation": (["COPD exacerbation"], ["AECOPD"]),
    "heart failure": (["heart failure"], ["CHF", "ADHF", "HFrEF"]),
    "ischemic stroke": (["ischemic stroke"], ["AIS"]),
    "gi bleed": (["GI bleed", "gastrointestinal bleeding"], ["UGIB", "GIB"]),
    "pulmonary embolism": (["pulmonary embolism"], ["PE"]),
    "myocardial infarction": (["myocardial infarction"], ["NSTEMI", "STEMI", "MI"]),
    "atrial fibrillation": (["atrial fibrillation"], ["AFib", "AF w/ RVR"]),
    "urinary tract infection": (["urinary tract infection"], ["UTI"]),
    "pancreatitis": (["pancreatitis"], ["acute panc"]),
    "cirrhosis": (["cirrhosis"], ["ESLD"]),
    "status epilepticus": (["status epilepticus"], ["SE"]),
}

# generic name -> (routes, doses in mg, shorthand or brand)
DRUGS = {
    "ceftriaxone": (["iv"], [1000, 2000], "CTX"),
    "vancomycin": (["iv"], [1000, 1250, 1500], "vanc"),
    "piperacillin-tazobactam": (["iv"], [3375, 4500], "pip-tazo"),
    "meropenem": (["iv"], [500, 1000], "mero"),
    "azithromycin": (["iv", "po"], [500], "azithro"),
    "furosemide": (["iv", "po"], [20, 40, 80], "Lasix"),
    "metoprolol": (["po", "iv"], [5, 12.5, 25], "Lopressor"),
    "amiodarone": (["po"], [200, 400], "amio"),
    "pantoprazole": (["iv", "po"], [40], "Protonix"),
    "enoxaparin": (["sc"], [40, 60, 80], "Lovenox"),
    "aspirin": (["po"], [81, 325], "ASA"),
    "atorvastatin": (["po"], [40, 80], "atorva"),
    "methylprednisolone": (["iv"], [40, 125], "Solu-Medrol"),
    "levetiracetam": (["iv", "po"], [500, 1000, 1500], "Keppra"),
    "acetaminophen": (["po", "iv"], [650, 1000], "APAP"),
    "albuterol": (["inh"], [2.5], "albut"),
    "digoxin": (["iv", "po"], [0.125, 0.25], "dig"),
    "fentanyl": (["iv"], [0.05, 0.1], "fent"),
    "levothyroxine": (["po"], [0.05, 0.1], "Synthroid"),
    "thiamine": (["iv"], [100, 500], "vit B1"),
    "ondansetron": (["iv"], [4], "Zofran"),
    "morphine": (["iv", "im"], [2, 4], "MSO4"),
}
ROUTE = {"iv": ["IV"], "po": ["PO"], "sc": ["SC", "SQ", "subQ"], "im": ["IM"], "inh": ["inh", "neb"]}
FREQ = (["daily", "every 8 hours", "every 12 hours"], ["q8h", "q12h", "q24h", "qd", "BID", "q6h"])
MED_LINE = (
    ["{d} {n} {r} {f}"],
    ["{d} {n} {f} {r}"],
    ["{r} {d} {n}, {f}", "{d}: {n} {r} ({f})"],
)
MED_HEAD = (["Meds:", "Active meds:"], ["MAR:", "Medications -"], ["Current orders:", "Rx:"])

VITAL_NAMES = {
    "hr": ["HR", "pulse", "heart rate"],
    "bp": ["BP", "NIBP", "ABP"],
    "rr": ["RR", "resp rate"],
    "spo2": ["SpO2", "sats", "O2 sat"],
    "temp": ["T", "Temp"],
}

# Filler carries no numbers, drugs, diagnoses, vitals, airway, pressor or code status facts.
OPENERS = (
    ["Nursing:", "Overnight:", "Per RN,"],
    ["Shift summary:", "Day team:"],
    ["Handoff:", "Charge RN notes,", "Addendum:"],
)
FILLER = (
    [
        "bed kept in low position with call light within reach.",
        "family updated at the bedside and questions were answered to their satisfaction.",
        "patient repositioned on schedule and skin checked at each turn.",
        "oral care completed and lips moistened for comfort.",
        "lines and dressings inspected, labels current and dressings intact.",
        "sequential compression devices applied to both legs and working properly.",
        "room lights dimmed overnight to support a normal sleep cycle.",
        "chaplain visit offered and family said they would think about it.",
        "case management to follow up regarding discharge planning needs later in the week.",
        "lives in a two story house with a spouse and an elderly dog.",
        "retired school bus driver who enjoys gardening and crossword puzzles.",
        "daughter is the preferred contact and usually visits after work.",
        "physical therapy will see the patient when the team feels it is appropriate.",
        "nutrition consult placed and recommendations will be reviewed on rounds.",
        "daily goals sheet reviewed with the multidisciplinary team during morning rounds.",
        "isolation signage checked and supplies restocked outside the door.",
        "glasses and hearing aids are stored in the labeled bag at the bedside.",
        "interpreter services are available if the family requests them.",
        "warm blankets provided after the patient reported feeling chilly.",
        "television kept on a music channel which seemed to be calming.",
        "belongings inventory completed and valuables sent home with relatives.",
        "plan of care discussed and will be revisited as the clinical picture evolves.",
        "continue routine unit protocols and reassess at the next scheduled interval.",
        "follow up pending studies and communicate results to the primary team.",
        "maintain fall precautions and aspiration precautions per unit policy.",
        "early mobility will be encouraged as tolerated with assistance of two staff.",
        "sleep hygiene bundle in place including earplugs and an eye mask.",
        "social work aware and will meet with the family about support resources.",
        "preferred pharmacy and outpatient clinic details were confirmed in the chart.",
        "eyes lubricated and head of bed kept elevated for comfort.",
        "linen changed and a partial bath given without incident.",
        "visiting hours and unit phone number were explained to relatives.",
        "no new concerns raised by bedside staff during this stretch.",
        "documentation from the outside facility has been requested and is awaited.",
        "the care team will reconvene in the afternoon to review progress.",
        "patient prefers to be addressed informally and likes the window shade open.",
        "whiteboard in the room updated with the names of the team members.",
        "pastoral and palliative resources were described as available on request.",
        "transport to imaging can be arranged with nursing support if ordered.",
        "equipment alarms reviewed and limits set according to unit standards.",
    ],
    [
        "heels floated on pillows to protect the skin.",
        "a neighbor is looking after the house while the family is away.",
        "education handout about the intensive care unit was given to visitors.",
        "discharge barriers will be discussed once the patient leaves the unit.",
        "safety checks performed at the start and end of the shift.",
        "patient dozed intermittently between care activities.",
        "previous records scanned into the chart by the unit clerk.",
        "advance planning paperwork folder is kept at the front desk.",
        "volunteer dropped off a reading cart for the family lounge.",
        "supplies at the bedside were restocked before handoff.",
        "parking validation was provided to visiting relatives.",
        "team will continue supportive measures and frequent reassessment.",
    ],
    [
        "a small sign about quiet time was placed on the door.",
        "son is traveling from out of state and expects to arrive soon.",
        "used to coach a youth soccer team and follows local games.",
        "occupational therapy referral will be considered at a later stage.",
        "communication board left within reach for easier requests.",
        "mattress settings adjusted for pressure relief.",
        "visitor badge issued at the front entrance of the unit.",
        "consult services will be looped in as questions arise.",
        "family brought photographs and a favorite blanket from home.",
        "environmental services cleaned the room during the morning.",
        "a meeting room can be booked if relatives want a longer discussion.",
        "rounding checklist completed and signed by the bedside nurse.",
    ],
)  # fmt: skip


def _pool(table, split):
    return table[0] + table[1 if split == "train" else 2]


def _pick(rng, table, split):
    return rng.choice(_pool(table, split))


def _cap(s):
    return s[:1].upper() + s[1:]


def _term(rng, dx, abbr):
    full, short = DX[dx]
    return rng.choice(short if abbr and short else full)


def _slices(rng, counts):
    first = min(SLICES, key=lambda s: (counts[s], rng.random()))
    chosen = [first]
    if first != "plain" and rng.random() < 0.3:
        others = [s for s in SLICES if s not in ("plain", first)]
        chosen.append(min(others, key=lambda s: (counts[s], rng.random())))
    for s in chosen:
        counts[s] += 1
    return chosen


def _sample(rng, slices):
    dxs = rng.sample(DIAGNOSES, rng.choice([1, 2, 2, 3]))
    if "abbreviation" in slices and not any(DX[d][1] for d in dxs):
        dxs[0] = "acute kidney injury"
        dxs = list(dict.fromkeys(dxs))
    drugs = rng.sample(list(DRUGS), rng.randint(1, 4))
    convertible = [n for n, (_, doses, _) in DRUGS.items() if max(doses) >= 500 or min(doses) < 1]
    if "unit_convert" in slices and not set(drugs) & set(convertible):
        drugs[0] = rng.choice(convertible)
    meds = []
    for name in drugs:
        routes, doses, _ = DRUGS[name]
        if "unit_convert" in slices and name in convertible:
            doses = [d for d in doses if d >= 500 or d < 1]
        meds.append({"name": name, "dose_mg": rng.choice(doses), "route": rng.choice(routes)})
    sbp = rng.randint(84, 168)
    vitals = {
        "hr": rng.randint(52, 138),
        "sbp": sbp,
        "dbp": sbp - rng.randint(32, 66),
        "rr": rng.randint(11, 32),
        "spo2": rng.randint(86, 100),
        "temp_c": round(rng.uniform(36.0, 39.6), 1),
    }
    for group in (["hr"], ["sbp", "dbp"], ["rr"], ["spo2"], ["temp_c"]):
        needed = group == ["temp_c"] and "unit_convert" in slices
        needed |= group == ["hr"] and "stale_value" in slices
        if not needed and rng.random() < 0.1:
            vitals.update(dict.fromkeys(group))
    code = rng.choices(["full", "dnr", "dni", "dnr_dni"], [5, 2, 1, 2])[0]
    return {
        "age": rng.randint(22, 93),
        "sex": rng.choice("MF"),
        "diagnoses": dxs,
        "vitals": vitals,
        "medications": meds,
        "on_ventilator": "dni" not in code and rng.random() < 0.35,
        "on_vasopressor": rng.random() < 0.3,
        "code_status": code,
    }


def _vitals_line(rng, gold, slices, split):
    v = dict(gold["vitals"])
    fahrenheit = None
    if "unit_convert" in slices:
        fahrenheit = round(v["temp_c"] * 9 / 5 + 32, 1)
        gold["vitals"]["temp_c"] = round((fahrenheit - 32) * 5 / 9, 1)

    def temp(f, c):
        return f"{f}{rng.choice([' F', 'F', ' deg F'])}" if fahrenheit else f"{c}"

    def shifted(x, lo, hi, top=999):
        return min(top, x + rng.choice([-1, 1]) * rng.randint(lo, hi))

    now, old = {}, {}
    if v["hr"] is not None:
        now["hr"], old["hr"] = str(v["hr"]), str(shifted(v["hr"], 20, 40))
    if v["sbp"] is not None:
        d = shifted(0, 18, 35)
        now["bp"] = f"{v['sbp']}/{v['dbp']}"
        old["bp"] = f"{v['sbp'] + d}/{v['dbp'] + d // 2}"
    if v["rr"] is not None:
        now["rr"], old["rr"] = str(v["rr"]), str(v["rr"] + rng.randint(6, 12))
    if v["spo2"] is not None:
        now["spo2"], old["spo2"] = f"{v['spo2']}%", f"{v['spo2'] - rng.randint(5, 12)}%"
    if v["temp_c"] is not None:
        delta = rng.choice([-1, 1]) * rng.uniform(0.8, 1.6)
        now["temp"] = temp(fahrenheit, v["temp_c"])
        old_f = round((fahrenheit or 0) + delta * 1.8, 1)
        old["temp"] = temp(old_f, round(v["temp_c"] + delta, 1))

    stale = []
    if "stale_value" in slices:
        stale = rng.sample(list(now), min(len(now), rng.randint(1, 2)))
    parts = []
    for key, value in now.items():
        name = rng.choice(VITAL_NAMES[key])
        if key in stale:
            parts.append(_pick(rng, STALE, split).format(k=name, old=old[key], new=value))
        else:
            parts.append(f"{name} {value}")
    rng.shuffle(parts)
    head = rng.choice(["Vitals: ", "VS: ", "", "Current: "])
    return head + rng.choice([", ", "; "] if stale else [", ", "; ", " | "]).join(parts) + "."


def _med_line(rng, med, slices, split):
    name, mg = med["name"], med["dose_mg"]
    dose = f"{mg:g} mg"
    if "unit_convert" in slices and mg >= 500:
        dose = f"{mg / 1000:g} g"
    elif "unit_convert" in slices and mg < 1:
        dose = f"{mg * 1000:g} mcg"
    short = "abbreviation" in slices
    return _pick(rng, MED_LINE, split).format(
        d=DRUGS[name][2] if short else name,
        n=dose,
        r=rng.choice(ROUTE[med["route"]]),
        f=rng.choice(FREQ[short]),
    )


def _filler(rng, sections, split):
    bodies = rng.sample(_pool(FILLER, split), len(_pool(FILLER, split)))
    sentences = [f"{_pick(rng, OPENERS, split)} {b}" for b in bodies]
    # Add whole sentences until the note is long enough, then spread the facts between them.
    words, used = sum(len(s.split()) for s in sections), []
    target = rng.randint(620, 680)
    while words < target and sentences:
        used.append(sentences.pop())
        words += len(used[-1].split())
    n = len(sections) + 1
    blocks = [" ".join(used[i::n]) for i in range(n)]
    mixed = [x for pair in zip(blocks, sections) for x in pair] + [blocks[-1]]
    return [x for x in mixed if x]


def _render(rng, gold, slices, split):
    abbr = "abbreviation" in slices
    header = _pick(rng, HEADER, split).format(
        age=gold["age"],
        sex=gold["sex"],
        word={"M": "male", "F": "female"}[gold["sex"]] if rng.random() < 0.5
        else {"M": "man", "F": "woman"}[gold["sex"]],
        day=rng.randint(1, 9),
    )  # fmt: skip
    terms = [_term(rng, d, abbr) for d in gold["diagnoses"]]
    dx_line = _pick(rng, DX_LINE, split).format(x=rng.choice([", ", "; ", " and "]).join(terms))
    others = [d for d in DIAGNOSES if d not in gold["diagnoses"]]
    negated, relative = rng.sample(others, 2)
    if "negation" in slices:
        neg = _cap(_pick(rng, NEGATION, split).format(x=_term(rng, negated, abbr)))
        dx_line = " ".join(rng.sample([dx_line, neg], 2))

    pressor = rng.choice(["NE", "levo"] if abbr else ["norepinephrine", "vasopressin"])
    pressor_line = _pick(rng, PRESSOR[gold["on_vasopressor"]], split).format(p=pressor)
    meds = [_med_line(rng, m, slices, split) for m in gold["medications"]]
    sections = [
        dx_line,
        _vitals_line(rng, gold, slices, split),
        _pick(rng, MED_HEAD, split) + rng.choice([" ", "\n- "]) + "; ".join(meds) + ".",
        "Resp: " + _pick(rng, VENT[gold["on_ventilator"]], split),
        _cap(pressor_line),
        _pick(rng, CODE[gold["code_status"]], split),
    ]
    if "family_history" in slices:
        rel = rng.choice(["mother", "father", "brother", "sister", "grandfather", "aunt"])
        line = _pick(rng, FAMILY, split).format(rel=rel, x=_term(rng, relative, abbr))
        sections.append(_cap(line))
    elif rng.random() < 0.2:
        sections.append(_pick(rng, NO_FAMILY, split))
    if rng.random() < 0.4:
        sections.append(
            f"Labs: Na {rng.randint(128, 148)}, K {rng.randint(30, 55) / 10}, "
            f"Cr {rng.randint(6, 32) / 10}, WBC {rng.randint(40, 220) / 10}."
        )
    rng.shuffle(sections)
    if "long_input" in slices:
        sections = _filler(rng, sections, split)
    return "\n".join([header + rng.choice([".", ""]), *sections])


def generate(n: int, seed: int, split: str) -> list[Example]:
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    rng = random.Random(f"{split}:{seed}")
    counts = dict.fromkeys(SLICES, 0)
    out = []
    for i in range(n):
        slices = _slices(rng, counts)
        gold = _sample(rng, slices)
        note = _render(rng, gold, slices, split)  # may round gold temp_c to the written F value
        gold = Extraction.model_validate(gold)
        out.append(Example(id=f"{split}-{seed}-{i:05d}", note=note, gold=gold, slices=slices))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate synthetic ICU notes with gold labels.")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    examples = generate(args.n, args.seed, args.split)
    args.out.write_text("".join(e.model_dump_json() + "\n" for e in examples))
    print(f"wrote {len(examples)} examples to {args.out}")


if __name__ == "__main__":
    main()
