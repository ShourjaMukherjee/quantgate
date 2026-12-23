# Log

Surprises, failures and decisions from real runs. M3, 16 GB.

- 2026-12-23: Base Qwen3-1.7B, 100 notes, constrained: about 21% exact match. Typical misses: Fahrenheit copied into temp_c, grams not converted to mg, brand names kept.
- 2026-12-23: Downloading Qwen3-1.7B took 8 min 49 s without an HF token, almost all of it on two of 12 files.
- 2026-12-23: Checked the thinking-block trap before training: the no-think inference prompt is an exact prefix of the training text, so training and `llama-server --reasoning off` agree (tokenizer template check, not yet llama.cpp's renderer).
- 2026-12-23: Shared 16 GB machine: `app.py` (voice UI, not ours) was running when training started, holding no lock. Training went ahead; its wall time may be slightly noisy.
- 2026-12-23: Paused training at iteration 40 of 600 (8 min in) to free the Mac. mlx-lm saves every 100 iterations by default, so nothing was saved and all of it was lost. Fix: save every 50, `train_lora.py --resume`, resumable runner, one rerunnable driver.
- 2026-12-23: Production trap in `mlx_lm` 0.32.2 (read in `tuner/trainer.py`, `lora.py`): `--resume-adapter-file` loads weights only. Adam moments reset to zero, an LR schedule would restart at step 0 (ours is constant), the iteration counter restarts at 1 (checkpoint names would overwrite earlier ones) and the same seed replays the data order. Fix: one `seg-<start>/` directory per segment and seed = seed + start. The optimizer reset remains.
- 2026-12-23: Training memory, run 1 (23 samples, from minute 4): peak phys_footprint 8.0 GB (the most the process held at once), typical 6.6 GB (varies with batch length, 4.3 to 8.0), RSS 0.7 GB (MLX's Metal buffers are mostly not counted in RSS, so RSS understates use by about 6 GB), swap 3.3 to 3.6 GB (system-wide, so not all ours), free memory down to 22%. This mlx-lm version printed no "Peak mem" line in its training output. Data: `results/train_memory_qwen3-1.7b_run1_partial.csv`.
- 2026-12-23: `/usr/bin/time -l uv run ...` reported a 0.08 GB peak footprint for the 8 GB training: it measures the wrapper, not the grandchild. Sample the process tree.
- 2026-12-23: Speed, run 1: about 40 target tokens/s (masked loss counts only the JSON), roughly 8 s per iteration, so 600 iterations is about 80 min plus validation (the first one took 99 s).
