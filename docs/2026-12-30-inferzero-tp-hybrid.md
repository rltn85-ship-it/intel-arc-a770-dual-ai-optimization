# InferZero on two A770s with fast compute and FP16 KV

The GGUF is unchanged. This release changes InferZero's tensor-parallel kernels and launch settings. The hybrid profile uses `--mode fast` for the quantized compute path and `ARC_FN_KV16=1` for the FP16 KV cache and float attention. The existing ordered KV selection kernels run in this profile. The added `IZ65_INT8_SELECT=1` switch also allows these kernels to run with the INT8 attention consumer on the measured A770 tensor layout. It is opt-in and is used by `fast-select`.

## Measured results

Paired runs use two A770 16 GB cards, a 150 W per-card limit, the same NemoChonk Nano IQ2_XXS GGUF, tensor parallelism, a 65,536-token context, 2,048-token prefill chunks, one slot, and Copy Draft depth 7. Each profile received the same 34 requests, including one cold 63,508-token prompt and three repeats. The 62K rows report a single prompt or its repeats, so they do not estimate variance across unrelated prompts. The first visible response excludes startup, external network and browser rendering time.

| Workload | Metric | Precise | Fast + FP16 KV |
|---|---|---:|---:|
| 2K | Prefill, tok/s | 811.97 | 1,145.14 |
| 2K | Decode, tok/s | 49.29 | 52.96 |
| 62K cold | Prefill, tok/s | 664.40 | 915.76 |
| 62K cold | Decode, tok/s | 40.62 | 46.63 |
| 62K cold | First visible response, s | 98.01 | 71.64 |
| 62K repeated | Decode, tok/s | 44.58 | 50.69 |
| General questions | Decode, tok/s | 57.51 | 63.35 |

The numerical and logic questions scored 11/12 in precise and 10/12 in hybrid. Hybrid missed one inventory state transition that precise got right. Hybrid's 62K code completion passed 5/5 input cases as delivered, and precise passed 2/5 because it omitted an import. The long code task evaluates one generated function. Both profiles passed 2K extraction, structured tool-call arguments, and the log-probability response check. Visible text matched on 18/31 streamed requests. These results characterize the measured workload and show a concrete accuracy trade-off.

The separate INT8 selection test raised cold 62K decode from 40.60 to 44.78 tok/s with all 15 streamed outputs matching. Reducing the INT8 attention split target from 512 to 256 lowered decode to 39.87 tok/s by itself and to 43.93 tok/s with INT8 selection enabled. Those split settings are omitted from the launcher.

## Build and run

Use a clean checkout of InferZero at commit `e72ca2d798445ccbda262c741961f2dca8734007`, with the upstream Linux build prerequisites and a working Intel OpenCL driver. The included cumulative patch applies directly to that revision. The patch includes the source differences for the tested TP build. It is an alternative to the older patch sequence in this repository. Applying it to a fresh checkout was checked against the measured source tree.

```bash
git -C "$IZ" checkout --detach e72ca2d798445ccbda262c741961f2dca8734007
git -C "$IZ" apply --check "$REPRO/patches/inferzero-arc/m66-tp-hybrid.patch"
git -C "$IZ" apply "$REPRO/patches/inferzero-arc/m66-tp-hybrid.patch"
(cd "$IZ" && bash build.sh runz serverz)
bash "$REPRO/tools/inferzero_arc_tp_hybrid.sh" "$IZ" "$MODEL" hybrid
```

Set `IZ` to the InferZero checkout, `REPRO` to this repository and `MODEL` to the local `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf`. The launcher provides `hybrid`, `precise`, `fast` and `fast-select` profiles. Start one profile at a time after freeing both GPUs. The launcher binds to loopback on port 18179 by default. Match the 150 W limits separately if comparing throughput. Model weights, binaries and deployment credentials are not part of the package.

[Measurements](../benchmarks/2026-12-30-inferzero-tp-hybrid.csv) · [Patch](../patches/inferzero-arc/m66-tp-hybrid.patch) · [Launcher](../tools/inferzero_arc_tp_hybrid.sh) · [Upstream license](../patches/inferzero-arc/LICENSE) · [Notice](../patches/inferzero-arc/NOTICE)
