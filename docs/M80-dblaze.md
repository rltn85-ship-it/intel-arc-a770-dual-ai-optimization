# M80 · DBlaze verification on two Intel Arc A770s

31 December 2026 · InferZero · NemoChonk Nano 95B A7B Preview GSQ-RCO IQ2_XXS

**Mask 8 improved decoding on both test prompts.** On the 63,508-token coding request, it raised median decode from 53.11 to 60.10 tok/s with prefix reuse. With an empty prompt cache it reached 53.85 tok/s, but the first visible character took 72.43 s. Reading the long prompt still dominated the wait. The experiment ended with the original automatic routing build restored.

[43 timed requests](../benchmarks/M80-dblaze.csv) · [Build and run](#reproduce-the-experiment) · [Previous transfer tests](M73-transfer.md)

## What changed

The control tries Copy Draft first and can ask a DBlaze V2 Q4_K_M sidecar for candidate tokens. The target model verifies them. Both tensor ranks use the same verification setting. The experiment reads a local bitmask once per request, keeping the target weights and the sidecar loaded across trials.

| Bit | Change |
|---:|---|
| 1 | Disable alternative candidate search. Keep the primary proposal and Copy paths. |
| 2 | Cap sidecar proposals at 7 below 16,384 prompt tokens, 5 below 49,152 and 3 thereafter. Copy retains its cap. |
| 4 | After at least three plain steps and three samples for a proposal source, compare its time per committed token with the plain moving average. Switch to Copy for the rest of this request if it exceeds the average by more than 3%. |
| 8 | Extend the existing 256-thread stream-read normalization path to eligible batches of 2–8 verification rows on both GPUs. Both ranks logged execution. |
| 16 | Skip sidecar proposals for the Copy control while keeping the sidecar resident. Tested with bit 8. |

## Measured rates

All rates are medians in tokens per second. The short task extracted five values from a fresh 2,048-token table twice per mask. The repeated coding task reused 63,488 tokens and evaluated only 20 new prompt tokens three times per mask. Its prefill rate is omitted from this comparison. Accepted/proposed counts include Copy.

| Mask | Short prefill | Short decode | Reused 62K decode | Change vs 0 | Accepted/proposed | Includes `import re` |
|---:|---:|---:|---:|---:|---:|:---:|
| 0 | 1177.1 | 57.70 | 53.11 | baseline | 64/119 | No |
| 1 | 1175.3 | 65.36 | 48.57 | −8.6% | 57/115 | No |
| 2 | 1174.8 | 60.02 | 53.38 | +0.5% | 63/100 | No |
| 4 | 1174.5 | 59.86 | 49.94 | −6.0% | 20/41 | No |
| 8 | 1176.2 | 63.86 | **60.10** | +13.1% | 88/140 | Yes |
| 9 | 1174.3 | **69.07** | 59.29 | +11.6% | 89/138 | Yes |
| 13 | 1174.7 | 68.96 | 53.01 | −0.2% | 31/53 | Yes |
| 24 | 1174.3 | 52.06 | 53.69 | +1.1% | 25/38 | Yes |

Short mask 0 ran at 55.05 then 60.34 tok/s. Comparing second runs only, mask 9 reached 69.19 tok/s (+14.7%). The shorter prompt never reduced the cap with bit 2 or triggered the cost cutoff with bit 4.

### Full 63,508-token input with zero prefix reuse

| Mask in run order | Prefill tok/s | Decode tok/s | First streamed token (s) | First visible character (s) | Complete (s) | Generated |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 907.27 | 47.27 | 70.09 | 72.24 | 73.93 | 185 |
| 8 | 904.38 | 53.85 | 70.31 | 72.43 | 73.73 | 188 |
| 0 | 905.51 | 47.65 | 70.22 | 72.36 | 74.03 | 185 |

Against the median of two controls, the single mask 8 run changed prefill by −0.2% and decode by +13.5%. End-to-end time fell by 0.25 s. These numbers describe one coding prompt. Repetition on varied prompts is needed before changing the default.

### Outputs and timing interpretation

All short answers matched `[1, 32, 63, 94, 24]`. All long answers matched the reference function definition by Python AST. Mask 8 also emitted `import re`, which the baseline omitted. This matters when the module has not already been imported. Generated code was never executed. A separate CLI check matched logits byte for byte at 32 positions across 262,144 vocabulary entries. That check did not exercise every server route.

For the long prompt the number of plain rounds fell from 84 to 56. Alternative acceptance rose from 4/17 to 8/16 and Copy acceptance from 12/18 to 22/25. The changed answer also changed the subsequent proposals. The observed gains combine kernel behavior and the generated sequence.

The CSV preserves trial order and omits a warm-up and two reset requests. `first_s` includes internal reasoning. `visible_s` measures the first non-whitespace character shown to the user. `reference_match` compares the short array or long function definition. The hash prefix covers the visible output. Per-source times are host intervals. Proposed tokens equal the sum of rows minus rounds. Switch codes 0, 1, 2 and 3 represent no cutoff, primary cutoff, alternative cutoff and the forced Copy control.

## Weight bandwidth estimate

Each [A770 16 GB](https://www.intel.com/content/www/us/en/products/sku/229151/intel-arc-a770-graphics-16gb/specifications.html) has a peak memory bandwidth of 560 GB/s. The target GGUF and the run's tensor split give the following **single-read model**, using decimal GB. The two GPUs both hold all 24 DeltaNet key heads and the single KV head. They split the 512 routed experts and the output vocabulary equally.

| Weight component | Assumed bytes per GPU per target row |
|---|---:|
| Replicated weights and one embedding lookup | 1,968,478,112 |
| Half the output projection | 173,015,040 |
| Routed expert weights, averaged over 10 of 512 experts with balanced routing | 236,298,240 |
| Total | 2,377,791,392 |

For ordinary one-token decoding, 560 GB/s divided by 2.378 GB gives **about 236 tok/s**. Perfectly splitting every active byte would give 402 tok/s, which misses the replication in this build.

For the long task, assume the replicated weights and head are read once per round and expert weights once per evaluated row. The control used 122 rounds and 241 rows for 185 generated tokens. Mask 8 used 101 rounds and 241 rows for 188 tokens. Under that optimistic reuse assumption, the weight-only rates are about 326 and 385 tok/s, respectively. With no reuse across rows, mask 8 would yield about 184 tok/s under the same single-read assumption.

These estimates exclude the sidecar, KV reads, staging, host-resident experts, inter-GPU synchronization, compute and launch overhead. They assume peak bandwidth and the GGUF representation throughout. The engine reserved 9.64 and 10.20 GiB of expert cache for 12.09 GiB per rank. Capacity alone does not tell us the cache hit rate. The timing runs did not measure physical VRAM traffic. Dividing measured throughput by these estimates cannot establish bandwidth utilization.

## Reproduce the experiment

Use a **fresh** [InferZero checkout](https://github.com/rizagp/inferzero/tree/e72ca2d798445ccbda262c741961f2dca8734007) with the upstream Linux build prerequisites and working Intel GPU drivers. The run used two A770 16 GB cards at 150 W each, tensor parallelism, one slot, a 65,536-token limit, 2,048-token prefill chunks, fast compute, FP16 KV and temperature zero. The launcher binds to loopback and leaves power management untouched.

Set `REPRO` to this repository and `IZ` to the fresh InferZero checkout. Supply `MODEL` and `DRAFT` as absolute paths to these two files.

- Target `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf` (28,141,301,344 bytes).
- [DBlaze V2 step 4000](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-DBlaze-V2/tree/6c47764e081cc5e009599d04560cbedece947e94/gguf-v2-step4000), Q4_K_M (433,291,776 bytes). SHA-256 `405d8ab10fd38ecfb02d946f1c4ed76ab864d953c2b2d67ea9d7f3061e9422e3`.

Use these patches in order. The [M66 base](../patches/inferzero-arc/m66-tp-hybrid.patch) plus [automatic routing changes](../patches/inferzero-arc/m80-from-m66.patch) recreate the control sources. The [lab patch](../patches/inferzero-arc/m80-lab.patch) adds the per-request mask. The chain was checked against 268 source files in the measured build.

```bash
set -euo pipefail
git -C "$IZ" checkout --detach e72ca2d798445ccbda262c741961f2dca8734007
for name in m66-tp-hybrid m80-from-m66 m80-lab; do
    patch="$REPRO/patches/inferzero-arc/$name.patch"
    git -C "$IZ" apply --check "$patch"
    git -C "$IZ" apply "$patch"
done
(cd "$IZ" && bash build.sh runz serverz)
export TRIAL=$(mktemp -d)
python3 "$REPRO/tools/M76-ko-mask.py" "$MODEL" "$TRIAL/ko.bin"
printf '0\n' > "$TRIAL/mask"
echo "Use this TRIAL directory in a second terminal $TRIAL"
bash "$REPRO/tools/inferzero_arc_m80.sh" "$IZ" "$MODEL" "$DRAFT" "$TRIAL/ko.bin" "$TRIAL/mask"
```

After the server is ready, set `TRIAL` in a second terminal to the printed directory and set `REPRO` again. The [input generator](../tools/m80_prompts.py) checks each request against its measured SHA-256 before printing any bytes. Use only the local masks in the table and wait for each response to finish before switching.

```bash
set -euo pipefail
send_m80() {
    printf '%s\n' "$1" > "$TRIAL/next"
    mv -- "$TRIAL/next" "$TRIAL/mask"
    python3 "$REPRO/tools/m80_prompts.py" "$2" |
        curl --fail --silent --show-error --no-buffer \
        -H 'Content-Type: application/json' --data-binary @- \
        http://127.0.0.1:18179/v1/chat/completions
}

# Example of a fresh long request followed by a repeated request
send_m80 8 short
send_m80 8 long
send_m80 8 long
```

For the original order, warm up once, then use the CSV's mask order. Use `short` for the short rows and `long` for both cold and reuse rows. Insert an extra short request with the upcoming mask immediately before runs 44 and 46. Verify the cache counts in the engine log before comparing runs. The first cold run follows the last timed short request. The profiler kept one server process for all requests.

[Launcher](../tools/inferzero_arc_m80.sh) · [Vocabulary mask tool](../tools/M76-ko-mask.py) · [Upstream license](../patches/inferzero-arc/LICENSE) · [Notice](../patches/inferzero-arc/NOTICE)
