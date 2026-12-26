# Log

Surprises, failures and decisions from real runs. M3, 16 GB.

- 2026-12-23: Base Qwen3-1.7B, 100 notes, constrained: about 21% exact match. Typical misses: Fahrenheit copied into temp_c, grams not converted to mg, brand names kept.
- 2026-12-23: Downloading Qwen3-1.7B took 8 min 49 s without an HF token, almost all of it on two of 12 files.
- 2026-12-23: Checked the thinking-block trap before training: the no-think inference prompt is an exact prefix of the training text, so training and `llama-server --reasoning off` agree (tokenizer template check, not yet llama.cpp's renderer).
- 2026-12-23: Shared 16 GB machine: `app.py` (a voice UI from another project) was running when training started, holding no lock. Training went ahead; its wall time may be slightly noisy.
- 2026-12-23: Paused training at iteration 40 of 600 (8 min in) to free the Mac. mlx-lm saves every 100 iterations by default, so nothing was saved and all of it was lost. Fix: save every 50, `train_lora.py --resume`, resumable runner, one rerunnable driver.
- 2026-12-23: Trap in `mlx_lm` 0.32.2 (read in `tuner/trainer.py`, `lora.py`): `--resume-adapter-file` loads weights only. Adam moments reset to zero, an LR schedule would restart at step 0 (mine is constant), the iteration counter restarts at 1 (checkpoint names would overwrite earlier ones) and the same seed replays the data order. Fix: one `seg-<start>/` directory per segment and seed = seed + start. The optimizer reset remains.
- 2026-12-23: Training memory, run 1 (23 samples, from minute 4): peak phys_footprint 8.0 GB (the most the process held at once), typical 6.6 GB (varies with batch length, 4.3 to 8.0), RSS 0.7 GB (MLX's Metal buffers are mostly not counted in RSS, so RSS understates use by about 6 GB), swap 3.3 to 3.6 GB (system-wide, so not all mine), free memory down to 22%. This mlx-lm version printed no "Peak mem" line in its training output. Data: `results/train_memory_qwen3-1.7b_run1_partial.csv`.
- 2026-12-23: `/usr/bin/time -l uv run ...` reported a 0.08 GB peak footprint for the 8 GB training: it measures the wrapper, not the grandchild. Sample the process tree.
- 2026-12-23: Speed, run 1: about 40 target tokens/s (masked loss counts only the JSON), roughly 8 s per iteration, so 600 iterations is about 80 min plus validation (the first one took 99 s).

## First pass: 300 iterations, F16 / Q4_K_M / Q2_K, first 200 test notes

- 2026-12-23: Training, 300 iterations: 43.7 min wall, 7.2 it/min, train loss 0.188 (it 10) to 0.007, valid loss 0.666, 0.030, 0.007, 0.003 (it 1, 100, 200, 300). Data is synthetic and templated, so the valid split shares its phrasings with train.
- 2026-12-23: Training memory: peak phys_footprint 8.3 GB, typical 6.1 GB, swinging 4 to 8 GB with batch length; RSS about 0.9 GB. Free memory fell to 15%, under the 25% floor I set (accepted for training). Plot: `results/train_memory_qwen3-1.7b.png`.
- 2026-12-23: The voice UI from the other project was up when training started and gone by the end. Swap fell from 6.6 to 2.8 GB in the first 2 min, probably its exit. Early training timings may be noisy; it was not running at the start or end of any of the three 200-note runs.
- 2026-12-23: The fuse finished between two 10 s memory samples, so its memory is unmeasured.
- 2026-12-23: Exact match on 200 notes: F16 72.5%, Q4_K_M 72.0%, Q2_K 0.0% (base model: about 21% on 100 notes).
- 2026-12-23: Valid loss 0.003 but 72.5% on test: the generator holds phrasings out of train. All ventilator misses checked are "ETT in place, on PRVC" (0 times in train, 17 misses of 18 occurrences at most), and 10 of 10 code_status misses with a matching line read "Do not intubate; CPR acceptable" (predicted full). A valid split drawn from train cannot see this.
- 2026-12-23: unit_convert is the worst slice (48.6%). The model learned to convert Fahrenheit but not to compute it: 12 of 47 F notes give a wrong Celsius number, median 0.6 C off. Do arithmetic in code, not in the model.
- 2026-12-23: Q4_K_M is the same accuracy as F16 (7 broke, 6 fixed, p=1) at 1.11 vs 3.45 GB, 2.5 vs 5.2 GB peak and 57 vs 23 tok/s. The gate still says BLOCK: with 200 notes the 95% CI allows a 4.0 point drop and the limit is 3.0. The test set is too small for the threshold, not the model worse.
- 2026-12-23: Q2_K: 100% schema valid, 0% exact, medication names like "iv". Constrained decoding hides a broken model from any check that only parses JSON. Why it collapses this hard is not yet verified.
- 2026-12-24: Q3_K_M on the same 200 notes: 49.5% exact (F16 72.5%), 55 broke, 9 fixed, delta -23.0 points, CI [-30.5, -15.5], McNemar p=3.5e-9. Critical errors 27.0% vs 9.0%. Field accuracy only fell from 97.5% to 94.2%: a few wrong fields per note are enough to sink exact match. The cliff starts between 4-bit and 3-bit.
- 2026-12-24: Q3_K_M saves 0.17 GB of file and 0.16 GB of peak memory over Q4_K_M and is not faster (52 vs 57 tok/s). Slices fall unevenly: abbreviation -39.5 points, long_input -34.2, unit_convert -5.4, stale_value -7.9. No imatrix was used for any variant yet.

## Can 2-bit be saved? (imatrix and IQ formats, same 200 notes)

- 2026-12-24: Read the Q2_K outputs properly. 0% is real, no single field causes it: 185 of 200 notes list six diagnoses (the schema cap), the ventilator flag is true on 125 of 146 notes where it should be false, age equals the heart rate 45 times.
- 2026-12-24: "Q2_K" is 3.62 bits per weight, not 2. Embeddings stay Q6_K (they are tied to the output head), attn_v / attn_output / ffn_down are Q3_K, only attn_q / attn_k / ffn_up / ffn_gate are really Q2_K.
- 2026-12-24: None of the first files used an importance matrix. `llama-imatrix` on 100 chunks of 512 tokens of training notes: 107 s. Q2_K with it: 0% -> 35.0% exact, field accuracy 46.6% -> 92.0%, same file size. The six-diagnosis padding drops from 185 notes to 7.
- 2026-12-24: Calibration text matters: Q2_K with an imatrix from WikiText gets 22.5%, from my own notes 35.0%.
- 2026-12-24: IQ3_XXS + imatrix: 44.0% at 0.75 GB (3.51 bpw), better and smaller than Q2_K. IQ2_M + imatrix: 8.5% at 0.70 GB (3.23 bpw). So the real floor for this model is somewhere around 3.5 bpw.
- 2026-12-24: Q3_K_M + imatrix: 49.5% -> 57.0%, critical errors 27.0% -> 11.0%. Helps, still 15 points under F16. Its unit_convert slice got worse (43.2% -> 24.3%), not explained.
- 2026-12-24: What stays broken at 2-bit after the imatrix: abbreviation notes score 0% (medications wrong on 29 of 38: "Lovenox" dropped, "meropenom", wrong drug for a brand name) and temp_c is left null 32 times.
- 2026-12-24: My zsh loop used `set -- $V` to split "Q2_K generic"; zsh does not word-split, both quantize calls failed, 25 minutes of nothing. Used a function with two arguments.
- 2026-12-24: Not tried: a LoRA trained on the frozen 2-bit weights, and Qwen3-0.6B at Q8_0 (same file size as 1.7B Q2_K).

## Repair adapter on the frozen 2-bit weights

- 2026-12-24: Plan: unpack the Q2_K (imatrix) GGUF to floats, train a LoRA on that with MLX, load it on the Q2_K file with `llama-server --lora`. Checked the adapter conversion first with the adapter I already had: base Q8_0 + converted adapter gets 76% on 50 notes (base alone was about 21%), so the transposes and alpha are right.
- 2026-12-24: Unpack with gguf-py's `quants.dequantize`. Relative error against the 16-bit weights: Q2_K layers (attn_q, attn_k, ffn_up, ffn_gate) 0.28 to 0.29, Q3_K layers (attn_v, attn_output, ffn_down) 0.15 to 0.16, Q6_K embeddings 0.018. The GGUF reader pads some tensors with leading 1-dims; first run died on that.
- 2026-12-24: Training: all 28 layers, rank 8, batch 1, 400 steps, 35 min, peak footprint 6.4 GB, free memory down to 22%. Valid loss 0.043 (step 1), 0.061, 0.025, 0.007, 0.007. Start loss 0.043 says the unpacked model is a damaged copy of the fine-tune, not garbage (16-bit: 0.003, base: 0.666).
- 2026-12-24: Q2_K + adapter on the 200 notes: 38.5% exact (35.0% without), field accuracy 94.2% (92.0%), critical errors 46.0% (28.5%). Gate: BLOCK.
- 2026-12-24: Why so little: it fixed temperature (49 -> 16 wrong), vasopressor (42 -> 5), diagnoses (15 -> 4), other vitals (21 -> 0), and broke medications (47 -> 82) and sex (0 -> 11). The broken ones are test-only phrasings: route-first orders ("IV ceftriaxone 2 g") are in 117 of 200 test notes (first count was 114, the pattern missed brand names) and 0 of 1500 train notes; "MICU admit: F, 64 yrs" is in 22 and 0. Output: name "iv ceftriaxone". The 16-bit model reads these fine.
- 2026-12-24: Slices moved in both directions: abbreviation 0.0% -> 26.3%, long_input 26.3% -> 50.0%, negation 37.8% -> 51.4%, plain 48.6% -> 35.1%.
- 2026-12-24: Not over-training. On test notes 201 to 300 (not used before): step 50 8%, step 150 27%, step 400 33%, no adapter 32%.
- 2026-12-24: Not checked: the same notes through MLX with the unpacked weights, to prove MLX and llama.cpp agree number for number. The fixed fields say the adapter does work in llama.cpp.
- 2026-12-24: I broke a run with a stray `head -c 0` in an `&&` chain. 4 minutes lost.

## Checks on the stored results (no model run)

- 2026-12-26: The gate only compares each variant with F16. Compared the small ones with each other, same 200 notes, paired (`scripts/ablate_stored.py`). Repair LoRA vs no adapter: fixed 44, broke 37, +3.5 points, CI [-5.5, +12.5], p=0.51. Not a difference. It changed 81 notes to move the score by 7.
- 2026-12-26: IQ3_XXS vs Q2_K (both imatrix): +9.0 [+1.5, +16.5], p=0.02. Domain vs generic imatrix on Q2_K: +12.5 [+6.5, +19.0], p=0.0002. Both real.
- 2026-12-26: Q3_K_M vs IQ3_XXS: +5.5 [-2.0, +12.5], p=0.18. Q3_K_M with vs without imatrix: +7.5 [+0.5, +14.5], p=0.06. 200 notes can't settle either.
- 2026-12-26: Split the notes by phrasing. 128 of 200 have a route-first order or the "MICU admit" header (neither is in train), 72 have neither. Exact match on the 72: F16 75.0%, Q2_K 37.5%, with repair 62.5%. On the 128: 71.1%, 33.6%, 25.0%. Medications right on the 128: 95.3%, 74.2%, 39.8%. Critical errors with repair: 16.7% on the 72, 62.5% on the 128.
- 2026-12-26: So the repair works on seen phrasings (37.5% -> 62.5%, still 12 points under F16) and hurts on unseen ones. The 72/128 split was chosen after seeing the errors, so treat it as an explanation, not a clean test.

## Which part breaks, and a better recipe at the same size

- 2026-12-26: Everything Q4_K_M with the domain imatrix, one tensor kind forced to Q2_K, 200 notes. Control (nothing forced) 71.0%. attn_q+attn_k 65.0% (saves 41 MB). token_embd 62.5% (153 MB). attn_v+attn_output 57.5% (49 MB). ffn_down 55.0% (128 MB). ffn_up+ffn_gate 52.0% (165 MB).
- 2026-12-26: Points lost per 100 MB saved: token_embd 6, ffn_up/gate 12, ffn_down 13, attn_q/k 15, attn_v/output 29. Stock Q2_K spends 243 of 736 MiB on a Q6_K word table.
- 2026-12-26: Mix A: token_embd Q3_K, attn_v/attn_output Q4_K, the rest Q3_K. 728 MiB (stock Q2_K: 736). 54.0% exact, critical errors 11.0%. Against Q2_K + imatrix: fixed 52, broke 14, +19.0 [+11.0, +26.5], p=3e-6. Against IQ3_XXS: +10.0 [+2.5, +17.5], p=0.012. Against Q3_K_M + imatrix (0.94 GB): -3.0 [-7.5, +1.5], p=0.26.
- 2026-12-26: Mix B: token_embd Q2_K, all attention Q4_K, MLP Q3_K. 720 MiB. 32.5%. The word table at 2-bit cost 8.5 points with 4-bit layers and far more with 3-bit layers. Not additive.
- 2026-12-26: The recipe was picked from runs on the test notes, so: mix A on test notes 201 to 300 (the ones kept aside for the adapter check) gets 56%, Q2_K + imatrix got 32% there. Fixed 27, broke 3.
- 2026-12-26: Only two recipes tried, by hand, per tensor kind. No per-layer search.
- 2026-12-26: First launch of the six runs did nothing: `"${EXTRA[@]}"` with EXTRA unset passes one empty argument in zsh and the runner refused it. 4 minutes lost.

## Grammar off

- 2026-12-26: Same notes, no JSON schema sent. Q4_K_M: 100% valid JSON, 99.5% schema-valid, 72.0% exact (same as with grammar). Q2_K + imatrix: 94.0% valid, 72.5% schema-valid, 34.0% exact (35.0% with). Plain Q2_K: 0% valid, every output runs to the token limit, 3231 s for 200 notes.
- 2026-12-26: Used Q4_K_M as the healthy model here, not F16, to keep the laptop usable. They differ by one note with the grammar on.
