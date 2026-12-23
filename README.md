# quantgate

What breaks when you quantize a small LLM, measured per slice, with a ship/block gate on top.

Task: synthetic ICU note -> strict JSON. Model: Qwen3 (1-4B) on an Apple M3, 16 GB.
All data is synthetic. Status: under construction, no results yet.

## Layout

| Path | Job |
|---|---|
| `src/quantgate/schema.py` | Extraction target and record formats |
| `src/quantgate/gen.py` | Synthetic notes with gold labels and trap slices |
| `src/quantgate/runner.py` | Run one model variant, record outputs, latency, memory |
| `src/quantgate/score.py` | Field accuracy, JSON validity, per-slice, paired flips vs baseline |
| `src/quantgate/gate.py` | `configs/gate.yaml` thresholds -> ship or block |
| `src/quantgate/report.py` | Results table and Pareto plot |
| `scripts/` | Model download, LoRA fine-tune, GGUF export |
