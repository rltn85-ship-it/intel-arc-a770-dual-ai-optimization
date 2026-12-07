# V4 layer-only results
Completed 2026-12-07 10:50 KST; 63/63 harness checks passed.

| Configuration | Decode t/s | Long t/s | Prefill t/s |
|---|---:|---:|---:|
| Control | 32.618 | 32.472 | 200.812 |
| Push | 33.995 | 33.479 | 228.539 |
| Reuse | 35.341 | 31.892 | 220.818 |
| Reuse 45:55 | 34.003 | 31.527 | 232.049 |
| Reuse 32K | 35.572 | 35.297 | 238.159 |
| Reuse MMID | 35.193 | 34.795 | 234.744 |
| Push repeat | 35.198 | 34.320 | 230.891 |

Best observed configuration: reuse with 32768 allocated context, +9.1% decode, +8.7% long decode and +18.6% prefill against v4 control. Push repeat nearly matches best decode; isolated reuse benefit is not established. Actual 32K prompt, long-running command-list lifetime and agent integration remain unvalidated. No production deployment.
