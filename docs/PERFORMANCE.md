# Performance and accuracy measurements (2026-12-28)

This document records the aligned benchmarks for the Gyro extension and the
optional Q8 KV-cache branch of the companion Gufo fork. All comparisons use
the same binary, model, prompt, context and speculative-decoding settings and
change only the option under test.

## Test environment

* Host: ROG Flow Z13 (2025), AMD Ryzen AI MAX+ 395 / Radeon 8060S (gfx1151),
  64 GB unified memory, Ubuntu Linux.
* Engine: Gufo `v0.44.0` source tree with the local extension build; Q8 runs
  use the custom `feat/kv8-q8-cache` branch (tested at core commit `3c95bdf`).
* Extension: `flash_next_gyro`, including TQ2/TQ3 (TQP5/6/7) and the optional
  `--kv-cache-type` provider option.
* Models: `Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf` and
  `Qwen3.8-Flash-Next-Gyro-L-TQ3_0.gguf`, with the shared Q8_0 MTP draft.
* Q8 vs F16: `gufo bench -p 14157 -n 1024 --speculative mtp` for the canonical
  TQ2 workload; real-text serve runs use
  `--speculative off --cache-ram-bytes off -c 16384`.

`gufo bench -c` means concurrency, not context. `tg4` (four generated tokens)
is not a stable regression metric because MTP startup effects dominate it;
the aligned comparisons below use `tg1024` and realistic 64-token or longer
generations.

## Prefill optimization (TQ2)

The community prefill path was optimized from the original extension baseline.
On the same `14157 / 1024` MTP workload, prefill increased from about
436.9 tok/s in the original extension to 1,135.4 tok/s in the final
`prefill-2.6x` build: a **2.60x prefill speedup**. Decode at a 1,024-token
generation is about 185–187 tok/s and is effectively unchanged; the gain is
specific to prefill. The optimization keeps the same numerical path and is
covered by the GPU trellis tests.

## Optional Q8 KV cache

`--kv-cache-type q8_0` stores K/V values as Q8_0 blocks. `index_k` remains
FP32 and `block_k` remains F16. The default is `f16`. Q8 is a capacity
feature, not a throughput feature.

### TQ2-M canonical benchmark (`14157 / 1024`, MTP)

| Build | Prefill tok/s | Decode tok/s | Change vs F16 |
|---|---:|---:|---|
| F16 (`-r 2` result) | 1143.13 | 190.625 | — |
| Q8_0 (`-r 2` result) | 924.078 | 186.142 | prefill -19.2%, decode -2.35% |
| F16 (single run) | 1149.69 | 188.575 | — |
| Q8_0 (single run) | 932.669 | 183.347 | prefill -18.9%, decode -2.8% |
| Historical F16 reference | 1135.38 | 186.842 | — |

The historical F16 value is within normal run-to-run variation of the paired
F16 run, so the workload is aligned with the earlier measurements.

### TQ2-M real text, serve AR

Single request, 64 generated tokens, F16 vs Q8:

| Prompt tokens | Metric | F16 | Q8_0 | Change |
|---:|---|---:|---:|---:|
| 1032 | prefill tok/s | 934.766 | 862.038 | -7.8% |
| 1032 | decode tok/s | 33.655 | 33.511 | -0.4% |
| 12396 | prefill tok/s | 1200.396 | 949.748 | -20.9% |
| 12396 | decode tok/s | 30.337 | 30.186 | -0.5% |

The prefill cost grows with context length; AR decode throughput is
effectively unchanged.

### TQ3-L real prompt (`1084 / 203`, MTP)

Tested with the TQ3 model exposed through a text-only symlink to avoid the
automatic vision-projector path:

| Build | Prefill tok/s | Decode tok/s | Accepted / drafted | Generated tokens |
|---|---:|---:|---:|---:|
| F16 | 708.122 | 49.9948 | 110 / 177 | 203 |
| Q8_0 | 653.245 | 52.6839 | 115 / 173 | 191 |

The Q8 run stopped earlier (191 vs 203 tokens) and had a slightly different
acceptance ratio, so the decode delta should not be read as a pure KV-format
effect. The paired prefill cost is about 8% on TQ3. An earlier same-workload
F16 reference was 766.166 / 49.8195; absolute prefill varied between runs.

## KV8 accuracy drift

Method: `gufo serve llm --speculative off --cache-ram-bytes off`,
`temperature=0`, `max_tokens=64`, `logprobs=20`. F16 and Q8_0 were run on the
same prompt and compared over the common prefix before the first greedy token
divergence. Metrics use the top-20 logprobs (top-20 mass is 99.6–99.95%, so
KL/JSD are top-20-normalized approximations):

| Model / prompt | Exact match | Common prefix | Top-1 prob abs diff mean / max | Chosen logprob abs diff mean / max | KL top-20 mean / max | JSD mean / max | Top-20 mass F16 / Q8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TQ2 / 1032 tokens | 9 / 64 | 9 | 0.00690 / 0.02982 | 0.00993 / 0.03514 | 0.00146 / 0.00846 | 0.00033 / 0.00199 | 0.9987 / 0.9987 |
| TQ2 / 12396 tokens | 64 / 64 | 64 | 0.00656 / 0.04767 | 0.00704 / 0.05013 | 0.00289 / 0.04063 | 0.00069 / 0.00683 | 0.9996 / 0.9994 |
| TQ3 / 1032 tokens | 64 / 64 | 64 | 0.01101 / 0.05628 | 0.01941 / 0.12353 | 0.00724 / 0.12373 | 0.00090 / 0.01343 | 0.9959 / 0.9961 |

The TQ2 short-prompt run diverged at token 9 (F16 ` in` vs Q8 ` the`); the
long-prompt and TQ3 runs matched all 64 tokens. Q8 is **not lossless**: the
measured drift is small in this sample, but a greedy divergence and a larger
TQ3 distribution shift were observed. This is evidence of limited drift, not a
task-level quality acceptance.

## Capacity and limitations

* At 128K, the declared K/V state drops from about **2.99 GB** (F16) to
  **1.53 GB** (Q8_0), saving about **1.36 GiB**.
* Q8 currently supports one session (`-j 1`) and rejects YaRN, DFlash2 and TP.
* TQ2 and TQ3 were tested with Q8. TQ3+Q8+vision and steering+Q8 combinations
  were not validated.
* Q8 requires the custom Gufo branch `feat/kv8-q8-cache`; stock Gufo's shared
  Flash-Next executor keeps F16-only KV storage.
* The Q8 option is opt-in per launch; existing non-Q8 services are unchanged.
