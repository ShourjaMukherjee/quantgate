"""The one prompt used for inference and for fine-tuning. Change it and every result is stale."""

import json

from quantgate.schema import DIAGNOSES, Extraction

SYSTEM = f"""You extract structured data from one ICU note. Reply with one JSON object only.

Rules:
- diagnoses: only conditions the patient has now. Skip negated, ruled-out, historical and family conditions. Use these names: {", ".join(DIAGNOSES)}.
- vitals: the current values. Use null when the note gives none. temp_c is Celsius with one decimal.
- medications: active orders with a dose. Omit continuous infusions (drips). name is the lower-case generic name. dose_mg is always in mg.
- on_ventilator, on_vasopressor: true only if the patient is on one now.
- code_status: full, dnr, dni or dnr_dni.

JSON schema:
{json.dumps(Extraction.model_json_schema(), separators=(",", ":"))}"""


def messages(note: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": note}]
