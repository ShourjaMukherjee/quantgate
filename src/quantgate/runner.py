"""Run one GGUF variant over a dataset through a private llama-server."""

import argparse
import ctypes
import json
import socket
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx

from quantgate.prompt import messages
from quantgate.schema import Example, Extraction, Prediction, RunMeta

CTX_SIZE = 8192
MAX_TOKENS = 1024
SEED = 0
WARMUP_NOTE = "54 year old female admitted with pneumonia. HR 92. Ceftriaxone 1 g iv. Full code."


def build_payload(note: str, constrained: bool) -> dict:
    payload = {
        "messages": messages(note),
        "temperature": 0,
        "top_k": 1,
        "seed": SEED,
        "max_tokens": MAX_TOKENS,
        "cache_prompt": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if constrained:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "extraction",
                "strict": True,
                "schema": Extraction.model_json_schema(),
            },
        }
    return payload


def read_stream(lines: Iterable[str], start: float, clock: Callable[[], float]) -> dict:
    """Collect text, timing and token counts from an OpenAI-style SSE stream."""
    parts: list[str] = []
    ttft = usage = finish = None
    for line in lines:
        if not line.startswith("data: "):
            continue
        data = line.removeprefix("data: ")
        if data == "[DONE]":
            break
        event = json.loads(data)
        if "error" in event:
            raise RuntimeError(f"llama-server error: {event['error']}")
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            if delta.get("reasoning_content"):
                raise RuntimeError("model produced reasoning; thinking must be off")
            if text := delta.get("content"):
                ttft = clock() - start if ttft is None else ttft
                parts.append(text)
            finish = choice.get("finish_reason") or finish
    total = clock() - start
    if usage is None or finish is None:
        raise RuntimeError("stream ended without usage or finish_reason")
    raw = "".join(parts)
    if "<think>" in raw:
        raise RuntimeError("model produced <think> text; thinking must be off")
    return {
        "raw": raw,
        "ttft_s": total if ttft is None else ttft,
        "total_s": total,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "finish_reason": finish,
    }


def parse_object(raw: str) -> dict | None:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def complete(client: httpx.Client, note: str, constrained: bool) -> dict:
    start = time.perf_counter()
    payload = build_payload(note, constrained)
    with client.stream("POST", "/v1/chat/completions", json=payload) as response:
        if response.is_error:
            response.read()
            raise RuntimeError(f"HTTP {response.status_code}: {response.text}")
        return read_stream(response.iter_lines(), start, time.perf_counter)


def peak_footprint(pid: int) -> int:
    """Kernel-tracked lifetime peak of phys_footprint (macOS), as reported by `footprint`."""
    info = (ctypes.c_uint64 * 64)()
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    if libproc.proc_pid_rusage(pid, 4, ctypes.byref(info)):
        raise OSError(ctypes.get_errno(), "proc_pid_rusage failed")
    # rusage_info_v4: 2 words of uuid, then ri_lifetime_max_phys_footprint is field 28.
    return info[2 + 28]


def server_command(model: Path, port: int) -> list[str]:
    return [
        "llama-server",
        *("--model", str(model)),
        *("--host", "127.0.0.1", "--port", str(port)),
        *("--gpu-layers", "all", "--fit", "off"),
        *("--ctx-size", str(CTX_SIZE), "--parallel", "1"),
        *("--seed", str(SEED), "--temp", "0"),
        *("--reasoning", "off"),
        # Weights read into memory, not mmapped, so phys_footprint counts them.
        *("--load-mode", "none"),
        # No host-RAM prompt cache: it would grow the footprint with the number of examples.
        *("--cache-ram", "0"),
    ]


@contextmanager
def server(model: Path) -> Iterator[tuple[httpx.Client, int]]:
    """Start llama-server on a free port; yield a client and the server pid."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryFile("w+") as log:
        process = subprocess.Popen(server_command(model, port), stdout=log, stderr=log)
        url = f"http://127.0.0.1:{port}"
        try:
            with httpx.Client(base_url=url, timeout=600, trust_env=False) as client:
                wait_healthy(client, process)
                yield client, process.pid
        except Exception:
            log.seek(0)
            print("".join(log.readlines()[-30:]))
            raise
        finally:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def wait_healthy(client: httpx.Client, process: subprocess.Popen, timeout: float = 300) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {process.returncode}")
        try:
            if client.get("/health").status_code == 200:
                return
        except httpx.TransportError:
            pass
        time.sleep(0.2)
    raise TimeoutError("llama-server did not become healthy")


def llama_version() -> str:
    out = subprocess.run(["llama-server", "--version"], check=False, capture_output=True, text=True)
    lines = (out.stdout + out.stderr).splitlines()
    return next((line for line in lines if line.startswith("version:")), "version: unknown")


def run(
    variant: str, model: Path, examples: list[Example], constrained: bool, out: Path
) -> RunMeta:
    directory = out / variant
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "run.json").unlink(missing_ok=True)
    truncated = 0
    with server(model) as (client, pid), (directory / "preds.jsonl").open("w") as preds:
        complete(client, WARMUP_NOTE, constrained)
        start = time.perf_counter()
        for example in examples:
            result = complete(client, example.note, constrained)
            truncated += result.pop("finish_reason") == "length"
            prediction = Prediction(id=example.id, parsed=parse_object(result["raw"]), **result)
            preds.write(prediction.model_dump_json() + "\n")
            preds.flush()
        wall = time.perf_counter() - start
        peak = peak_footprint(pid)
    meta = RunMeta(
        variant=variant,
        backend="llama.cpp",
        model_path=str(model),
        model_bytes=model.stat().st_size,
        constrained=constrained,
        peak_rss_bytes=peak,
        n_examples=len(examples),
        wall_s=wall,
        notes=(
            "peak_rss_bytes is macOS lifetime-max phys_footprint (not RSS), load-mode none; "
            f"ctx {CTX_SIZE}, max_tokens {MAX_TOKENS}, truncated {truncated}; "
            f"thinking off (--reasoning off); llama.cpp {llama_version()}"
        ),
    )
    (directory / "run.json").write_text(meta.model_dump_json(indent=2) + "\n")
    return meta


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--no-constrain", action="store_true", help="send no JSON schema")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args(argv)
    if not args.model.is_file():
        ap.error(f"model not found: {args.model}")
    lines = [line for line in args.data.read_text().splitlines() if line.strip()]
    examples = [Example.model_validate_json(line) for line in lines[: args.limit]]
    meta = run(args.variant, args.model, examples, not args.no_constrain, args.out)
    print(
        f"{meta.variant}: {meta.n_examples} examples in {meta.wall_s:.1f}s, "
        f"peak {meta.peak_rss_bytes / 1e9:.2f} GB"
    )


if __name__ == "__main__":
    main()
