import json
from contextlib import contextmanager
from itertools import count
from pathlib import Path

import httpx
import pytest

from quantgate import runner
from quantgate.schema import Example, Extraction

MODEL = Path(__file__).resolve().parents[1] / "models" / "Qwen3-1.7B-Q4_K_M.gguf"
USAGE = {"prompt_tokens": 800, "completion_tokens": 2}


def sse(*events: dict) -> list[str]:
    return [f"data: {json.dumps(event)}" for event in events] + ["", "data: [DONE]"]


def chunk(delta: dict, finish: str | None = None) -> dict:
    return {"choices": [{"delta": delta, "finish_reason": finish}]}


STREAM = sse(
    chunk({"role": "assistant", "content": None}),
    chunk({"content": '{"a":'}),
    chunk({"content": "1}"}),
    chunk({}, "stop"),
    {"choices": [], "usage": USAGE},
)


def ticks():
    counter = count(1)
    return lambda: float(next(counter))


def test_payload_constrained():
    payload = runner.build_payload("note", constrained=True)
    assert payload["messages"][-1] == {"role": "user", "content": "note"}
    assert payload["temperature"] == 0 and payload["stream"]
    schema = payload["response_format"]["json_schema"]["schema"]
    assert schema == Extraction.model_json_schema()


def test_payload_unconstrained_sends_no_schema():
    assert "response_format" not in runner.build_payload("note", constrained=False)


def test_read_stream():
    result = runner.read_stream(STREAM, 0.0, ticks())
    assert result == {
        "raw": '{"a":1}',
        "ttft_s": 1.0,
        "total_s": 2.0,
        "finish_reason": "stop",
        **USAGE,
    }


@pytest.mark.parametrize("delta", [{"reasoning_content": "hm"}, {"content": "<think>"}])
def test_read_stream_rejects_thinking(delta):
    stream = sse(chunk(delta, "stop"), {"choices": [], "usage": USAGE})
    with pytest.raises(RuntimeError, match="thinking"):
        runner.read_stream(stream, 0.0, ticks())


def test_read_stream_rejects_cut_off_stream():
    with pytest.raises(RuntimeError, match="without usage"):
        runner.read_stream(sse(chunk({"content": "{"})), 0.0, ticks())


@pytest.mark.parametrize(
    ("raw", "parsed"),
    [('{"a": 1}', {"a": 1}), ("[1]", None), ('```json\n{"a": 1}\n```', None), ("", None)],
)
def test_parse_object(raw, parsed):
    assert runner.parse_object(raw) == parsed


def test_complete_over_fake_transport():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(200, text="\n".join(STREAM))

    with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://x") as client:
        assert runner.complete(client, "note", constrained=True)["raw"] == '{"a":1}'


def test_complete_surfaces_http_errors():
    transport = httpx.MockTransport(lambda _: httpx.Response(400, text="context too long"))
    client = httpx.Client(transport=transport, base_url="http://x")
    with client, pytest.raises(RuntimeError, match="context too long"):
        runner.complete(client, "note", constrained=True)


@pytest.mark.slow
@pytest.mark.skipif(not MODEL.is_file(), reason="model not downloaded")
def test_real_server_returns_schema_valid_json():
    with runner.server(MODEL) as (client, pid):
        result = runner.complete(client, runner.WARMUP_NOTE, constrained=True)
        assert runner.peak_footprint(pid) > MODEL.stat().st_size
    Extraction.model_validate_json(result["raw"])


def test_run_resumes_after_interrupt(tmp_path, monkeypatch):
    asked = []

    @contextmanager
    def fake_server(model, lora=None):
        yield None, 0

    def fake_complete(client, note, constrained):
        if note == "c" and "c" not in asked:
            asked.append(note)
            raise KeyboardInterrupt
        asked.append(note)
        keys = {"raw": "{}", "ttft_s": 0.1, "total_s": 0.2, "finish_reason": "stop"}
        return {**keys, "prompt_tokens": 1, "completion_tokens": 1}

    monkeypatch.setattr(runner, "server", fake_server)
    monkeypatch.setattr(runner, "complete", fake_complete)
    monkeypatch.setattr(runner, "peak_footprint", lambda pid: 100)
    monkeypatch.setattr(runner, "llama_version", lambda: "test")
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    gold = Extraction.model_validate(
        {
            "age": 1, "sex": "F", "diagnoses": [], "medications": [], "code_status": "full",
            "vitals": dict.fromkeys(["hr", "sbp", "dbp", "rr", "spo2", "temp_c"]),
            "on_ventilator": False, "on_vasopressor": False,
        }
    )  # fmt: skip
    examples = [Example(id=n, note=n, gold=gold, slices=["plain"]) for n in "abcd"]
    preds = tmp_path / "v" / "preds.jsonl"

    with pytest.raises(KeyboardInterrupt):
        runner.run("v", model, examples, True, tmp_path)
    preds.write_text(preds.read_text() + '{"id": "c", "ra')  # torn write
    asked[:] = ["c"]
    meta = runner.run("v", model, examples, True, tmp_path)

    assert asked[1:] == [runner.WARMUP_NOTE, "c", "d"]
    assert [json.loads(line)["id"] for line in preds.read_text().splitlines()] == list("abcd")
    assert meta.n_examples == 4 and "resumed, 2 segments" in meta.notes
