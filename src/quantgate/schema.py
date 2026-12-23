"""Shared contract: the extraction target and the record formats every module reads or writes.

Files:
  data/<split>.jsonl          one Example per line
  results/<variant>/preds.jsonl   one Prediction per line
  results/<variant>/run.json      one RunMeta
  results/<variant>/scores.json   written by score.py
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DIAGNOSES = [
    "sepsis", "pneumonia", "ards", "acute kidney injury", "diabetic ketoacidosis",
    "copd exacerbation", "heart failure", "ischemic stroke", "gi bleed", "pulmonary embolism",
    "myocardial infarction", "atrial fibrillation", "urinary tract infection", "pancreatitis",
    "cirrhosis", "status epilepticus",
]  # fmt: skip
Diagnosis = Literal[*DIAGNOSES]

SLICES = [
    "plain",          # no trap
    "negation",       # "no evidence of PE", "ruled out MI" -> must not be extracted
    "abbreviation",   # AKI, CHF, DKA, NE, q8h ...
    "unit_convert",   # temp in F, dose in g -> schema wants C and mg
    "stale_value",    # an older vital next to the current one
    "family_history", # the diagnosis belongs to a relative
    "long_input",     # > 600 words of filler around the facts
]  # fmt: skip


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Vitals(_Strict):
    """Current values only. null when the note does not give one."""

    hr: int | None
    sbp: int | None
    dbp: int | None
    rr: int | None
    spo2: int | None
    temp_c: float | None  # one decimal


class Medication(_Strict):
    name: str  # lower-case generic name
    dose_mg: float  # always mg; notes may say g or mcg
    route: Literal["iv", "po", "sc", "im", "inh"]


class Extraction(_Strict):
    age: int
    sex: Literal["M", "F"]
    # max_length stops a constrained decoder from repeating one item until the token cap
    diagnoses: list[Diagnosis] = Field(max_length=6)  # affirmed, current, of the patient
    vitals: Vitals
    medications: list[Medication] = Field(max_length=8)
    on_ventilator: bool
    on_vasopressor: bool
    code_status: Literal["full", "dnr", "dni", "dnr_dni"]


class Example(_Strict):
    id: str
    note: str
    gold: Extraction
    slices: list[str]  # subset of SLICES, never empty


class Prediction(_Strict):
    id: str
    raw: str  # model text, untouched
    parsed: dict | None  # json.loads(raw) if it parses to an object, else None
    ttft_s: float
    total_s: float
    prompt_tokens: int
    completion_tokens: int


class RunMeta(_Strict):
    variant: str  # e.g. "qwen3-1.7b-q4_k_m"
    backend: Literal["llama.cpp", "mlx"]
    model_path: str
    model_bytes: int
    constrained: bool  # JSON-schema constrained decoding on?
    peak_rss_bytes: int
    n_examples: int
    wall_s: float
    notes: str = ""
