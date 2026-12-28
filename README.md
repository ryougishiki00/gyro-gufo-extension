# Qwen3.8 Flash-Next Gyro-M / Gyro-L (thin community extension)

This extension serves the Agention `Qwen3.8-Flash-Next-Gyro-M-TQ2_0` and
`Qwen3.8-Flash-Next-Gyro-L-TQ3_0` artifacts through **Gufo's shared
Flash-Next runtime**. It is deliberately thin: it owns only the pieces that
are specific to the Gyro trellis format.

## What this extension contributes

* `WeightSource` — opens the Gyro GGUF (with core's unsized tensors allowed),
  binds Gufo's public `ModelWeights` with a modified `Get()` that accepts
  `TQ2_T` (GGML id 144) and the TQ3 pair-trellis family `TQP5`/`TQP6`/`TQP7`
  (ids 147–149) for the three routed-expert tensors of every layer, and uploads
  those tensors from the mapped shards. A per-tensor `format_state` carries the
  `prism.hadamard.*` sign pointer to the stages.
* `Stages` — overrides only `Linear` and `LinearGroup` for the routed experts
  (and uses the runner's scratch for the codebook and sign vectors). Gufo's
  default stages still run the dense projections, attention, gated DeltaNet,
  shared expert, SwiGLU and MoE epilogue, and own all pass scheduling. The
  stages expose the optional `kSteering` hook used by the custom Gufo branch.
* Trellis kernels — `gyro/rocm/trellis.hip.cpp`, including the block-Hadamard
  rotation, WMMA expert-bucketed prefill, and TQP5/6/7 decode paths. The
  vendored `gyro/tq_ref.*` is the normative byte-level format definition and
  the test oracle.

The MTP draft is the separate shared `Q8_0` artifact (`mtp-Qwen3.8-Flash-Next-
shared-Q8_0.gguf`); Gufo owns drafting with `mtp` / 7 draft tokens / 1 minimum.
The tokenizer, chat template, n-gram table and vision encoder are Gufo's.

## Optional custom Gufo features

The upstream Gufo shared runtime is the compatibility target. Two features
need matching branches of the companion Gufo fork
`https://github.com/ryougishiki00/gufo`:

* **Q8 KV cache** — branch `feat/kv8-q8-cache`. The extension exposes
  `--kv-cache-type q8_0` for `serve`, `bench` and `prompt`; the default remains
  `f16`. K/V values become Q8_0 while `index_k` stays FP32 and `block_k` F16.
  At 128K it reduces declared K/V state from about 2.99 GB to 1.53 GB (about
  1.36 GiB saved). It is a capacity option, not a speedup: measured prefill is
  roughly 8–21% slower depending on context and decode is roughly flat. Q8
  currently supports a single session only and rejects YaRN, DFlash2 and TP.
  TQ2 and TQ3 were tested; TQ3+Q8+vision and steering+Q8 are not validated.
  Stock Gufo does not implement this option.
* **Steering vectors** — branch `feat/steering-min`. The stages opt into the
  engine's `kSteering` hook, so a control vector can be registered as an
  addition (or ablation) while still running through the Gyro expert path.
  TQ2 and TQ3 were tested with a 48-layer control vector; stock Gufo still has
  the built-in-traversal restriction.

Both combinations require rebuilding the extension against the matching Gufo
branch. The performance and accuracy evidence for the Q8 branch is in
[`docs/PERFORMANCE.md`](docs/PERFORMANCE.md).

## What this release does **not** preserve

* **No expert streaming.** The routed experts are resident.
  `--expert-cache-bytes` is not accepted here.
* **No LoRA support.** LoRA over the Gyro custom stages is not implemented in
  this release; it remains future work.
* **No F16 mmproj sidecar.** Gufo's vision encoder requires BF16 weights; use
  `mmproj-BF16.gguf`. The model's BF16 projector works; a nearby F16-only
  projector file is not a substitute.

These are capabilities of the older private engine or of the custom Gufo
branches, not regressions of the community release.

## Build / serve

Configure Gufo with this directory as an extension source, then serve with the
Gyro GGUF, the Q8_0 MTP draft and the BF16 projector. For the optional Q8 KV
cache, build and use the companion branch `feat/kv8-q8-cache` instead of stock
Gufo:

```
gufo serve \
  --model Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf \
  --mtp-model mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf \
  --mmproj mmproj-BF16.gguf \
  --port 5919

# custom Gufo branch feat/kv8-q8-cache:
gufo serve llm \
  --model Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf \
  --mtp-model mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf \
  --speculative mtp \
  --kv-cache-type q8_0 \
  -c 131072 -j 1 --cache-ram-bytes off \
  --port 8098
```

The provider id is `flash-next-gyro-m` and the GGUF key is
`gguf:qwen4exp-gyro` (distinct from the built-in `gguf:qwen4exp`).

## Tests

* `flash_next_gyro.codec` — vendored codec goldens and Hadamard round trip.
* `flash_next_gyro.trellis_ops` — GPU trellis gate/up and down vs. the scalar
  reference decoder, including TQP5/6/7 and large expert buckets.
* `flash_next_gyro.probe` — real-artifact probe and trunk binding; skipped
  unless `FLASH_NEXT_GYRO_MODEL` names the GGUF.

See [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md) for aligned KV8 performance
and accuracy measurements, and [`docs/VALIDATION.md`](docs/VALIDATION.md) for
the historical bring-up validation record.
