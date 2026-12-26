# InferZero on two Arc A770s, rounds 1–4

NemoChonk Nano 95B-A7B Preview GSQ-RCO IQ2_XXS on a P620. Two A770 16 GiB cards handle 20 layers each. Context capacity is 65,536 tokens, prefill chunk 2,048, one slot, precise mode. Host memory participates. This is an alternate engine, independent of the SYCL service.

## What changed

| Round | Change | Measurement | Before | After |
|---|---|---|---:|---:|
| 1 | Overlap prompt chunks across stages | 63,488-token prefill, tok/s | 328.18 | 612.96 |
| 2 | Query path 3 and single-row stream normalization | 63,488-token decode, tok/s | 28.69 | 31.96 |
| 3 | Input-only copy proposals with model verification | Repetitive 63,488-token replay decode, tok/s | 31.99 | 63.55 |
| 4 | Host expert reads, expert row grouping, GEMV rows and IQ sign computation | Six ordinary Korean questions, decode tok/s | 43.31 | 47.12 |

Each row has its own paired control. Do not multiply the gains. The long replay uses 256 generated tokens. Fixed 2,048-token input uses 96. Both matched their reference token sequences on these runs. The [measurements](../benchmarks/2026-12-27-inferzero-tuning.json) include separate prefill and decode figures.

**Ordinary conversation.** Round 4 used two alternating pairs of runs. Each set produced 2,235 tokens across six questions. Pooling generated tokens over reported generation time per set and averaging the two rates gave +8.8%. Mean total HTTP time for six requests fell from 53.29 to 49.09 seconds. The visible and combined reasoning/answer digests and token counts matched for six questions and two additional controls. Code and literal copying are excluded from the conversation score. No claim of equivalence on arbitrary prompts or to BF16.

**Trade-off.** On the paired round 4 long replay, decode rose from 62.94 to 66.14 tok/s but prefill decreased from 711.71 to 703.72 tok/s. Total engine time increased from 93.26 to 94.07 seconds. The high copy rate depends on repetition. Prompts below 128 tokens skip speculation. Up to seven proposed tokens are verified by the model. A more aggressive draft mode previously changed answers and is excluded.

## Reproduction

Use a clean worktree of [InferZero at e72ca2d](https://github.com/rizagp/inferzero/tree/e72ca2d798445ccbda262c741961f2dca8734007). Follow the upstream build prerequisites. The [cumulative patch](../patches/inferzero-arc/r4.patch) replaces earlier InferZero patches. Apply it once to the upstream revision. Run from the root of this benchmark repository and set IZ and MODEL to your paths first.

```bash
test "$(git -C "$IZ" rev-parse HEAD)" = e72ca2d798445ccbda262c741961f2dca8734007
git -C "$IZ" apply --check "$PWD/patches/inferzero-arc/r4.patch"
git -C "$IZ" apply "$PWD/patches/inferzero-arc/r4.patch"
(cd "$IZ" && bash build.sh serverz && bash build.sh runz)
bash tools/inferzero_arc.sh "$IZ" "$MODEL" r4
```

Use r3 with the same binary for the previous settings. Start each run in a clean shell with both cards free and ample RAM (the lab checked for over 70 GiB available). The [launcher](../tools/inferzero_arc.sh) binds to loopback only. It does not start or stop any other service. Obtain model weights separately. The patch changes InferZero's execution, copy planner, kernels, and instrumentation. Changed files are identified by their diff headers. Upstream [license](../patches/inferzero-arc/LICENSE) and [notices](../patches/inferzero-arc/NOTICE) accompany the patch.
