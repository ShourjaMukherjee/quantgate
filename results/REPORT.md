# Results

| variant | size GB | peak mem GB | json valid | schema valid | exact match | critical errors | broke/fixed | worst slice | TTFT p50 s | total p95 s | tok/s | gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ft-f16 | 3.45 | 5.20 | 100.0% | 100.0% | 72.5% | 9.0% | - | - | 0.20 | 8.55 | 23.2 | SHIP (no baseline) |
| ft-q4_k_m | 1.11 | 2.48 | 100.0% | 100.0% | 72.0% | 8.5% | 7/6 vs ft-f16 | negation -2.7% (n=37) | 0.21 | 4.14 | 57.4 | BLOCK |
| ft-q3_k_m | 0.94 | 2.32 | 100.0% | 100.0% | 49.5% | 27.0% | 55/9 vs ft-f16 | abbreviation -39.5% (n=38) | 0.21 | 4.56 | 52.3 | BLOCK |
| ft-q2_k | 0.78 | 2.16 | 100.0% | 100.0% | 0.0% | 99.5% | 145/0 vs ft-f16 | plain -86.5% (n=37) | 0.21 | 5.67 | 59.6 | BLOCK |

## Exact match by slice (n)

| variant | plain | negation | abbreviation | unit_convert | stale_value | family_history | long_input |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ft-f16 | 86.5% (37) | 73.0% (37) | 68.4% (38) | 48.6% (37) | 73.7% (38) | 65.8% (38) | 68.4% (38) |
| ft-q4_k_m | 89.2% (37) | 70.3% (37) | 71.1% (38) | 48.6% (37) | 76.3% (38) | 65.8% (38) | 68.4% (38) |
| ft-q3_k_m | 59.5% (37) | 48.6% (37) | 28.9% (38) | 43.2% (37) | 65.8% (38) | 47.4% (38) | 34.2% (38) |
| ft-q2_k | 0.0% (37) | 0.0% (37) | 0.0% (38) | 0.0% (37) | 0.0% (38) | 0.0% (38) | 0.0% (38) |

![Pareto](pareto.png)
