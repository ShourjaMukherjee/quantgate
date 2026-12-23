# Fine-tune and quantize

Run from the repo root. `data/train.jsonl` must exist.

The whole 1.7B pipeline (train, export, ladder, latency pass, report). Finished steps are skipped:

```sh
uv run python scripts/run_pipeline.py             # --dry-run shows what is left
```

Pause with Ctrl-C or `kill <pid>`; run the same command to resume. Training loses at most 50
iterations, a ladder run at most one note. Ladder runs that shared the machine carry no timings;
the latency pass measures each variant alone. `scripts/sample_memory.py` records memory to CSV.

Single steps:

```sh
M="uv run --with mlx-lm==0.32.2"
$M python scripts/train_lora.py                  # Qwen3-4B; --size 1.7b for the small one
$M --with pyarrow python scripts/make_calibration.py
uv run python scripts/export_gguf.py --model models/qwen3-4b-fused
```

For 1.7B add `--model Qwen/Qwen3-1.7B` to `make_calibration.py` and export `qwen3-1.7b-fused`.
Outputs: `adapters/<name>/`, `models/<name>-fused/`, `models/<name>-gguf/*.gguf`.

## Cost on an M3 16 GB (estimates, not measured; close other model servers first)

| step | 4B time / peak | 1.7B time / peak |
|---|---|---|
| train (800 / 600 iters) | 1-2 h / 10-13 GB | 1 h / 6-8 GB |
| fuse + F16 convert | 5 min / 9 GB | 2 min / 4 GB |
| imatrix, 2 x 100 chunks | 20 min / 10 GB | 5 min / 5 GB |
| ladder, 10 quantizations | 20 min / 3 GB | 8 min / 2 GB |

Disk: ~45 GB (4B), ~20 GB (1.7B). Out of memory: `--num-layers 4`. Longest example: 1875 tokens.

## Traps

- **Thinking mode.** Qwen3-1.7B is a hybrid model: its template trains the target as
  `<think>\n\n</think>\n\n{json}`. Infer with thinking off (`llama-server --reasoning off`, or
  `enable_thinking=False`), or the prompt differs from training. 4B-2507 has no think block.
- **Tokenizer files.** mlx-lm saves with transformers 5, the converter pins 4.57.6. `train_lora.py`
  copies the base tokenizer and chat template over the fused dir; do the same if you fuse by hand.
- **Resume.** `mlx_lm lora --resume-adapter-file` restores weights only: Adam moments restart at
  zero, the LR schedule restarts at step 0 and the data order repeats. `--resume` changes the seed
  to avoid replaying batches; the optimizer state is still lost.
- **Memory.** Read `phys_footprint`, not RSS: MLX buffers barely show in RSS.
- **Truncation.** mlx-lm cuts long examples from the end, which removes the target JSON.
- **Merge, then quantize.** Quantizing the merged model measures the model you ship. A quantized
  base plus a separate F16 adapter is a different model; do not compare the two as one variant.
- **imatrix.** Both corpora have equal characters and chunk count, so only the text differs.
  Generic is WikiText-2 (CC BY-SA 3.0). `--parse-special` keeps chat markers as single tokens.
- **Stale files.** The export rebuilds a file only when its input is newer; delete the GGUF dir
  after changing `--chunks` or `--ctx`.
- **Converter.** Homebrew ships none; the export clones the matching tag into `third_party/`.
