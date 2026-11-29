# Qwen3.8 Flash-Next Gyro-M (thin community extension)

This extension serves the Agention `Qwen3.8-Flash-Next-Gyro-M-TQ2_0` artifact
through **Gufo's shared Flash-Next runtime**. It is deliberately thin: it owns
only the pieces that are specific to the Gyro trellis format.

## What this extension contributes

* `WeightSource` — opens the Gyro GGUF (with core's unsized tensors allowed),
  binds Gufo's public `ModelWeights` with a modified `Get()` that accepts
  `TQ2_T` (GGML id 144) for the three routed-expert tensors of every layer,
  and uploads those tensors from the mapped shards. A per-tensor
  `format_state` carries the `prism.hadamard.*` sign pointer to the stages.
* `Stages` — overrides only `Linear` and `LinearGroup` for the routed experts
  (and uses the runner's scratch for the codebook and sign vectors). Gufo's
  default stages still run the dense projections, attention, gated DeltaNet,
  shared expert, SwiGLU and MoE epilogue, and own all pass scheduling.
* Trellis kernels — `gyro/rocm/trellis.hip.cpp`, including the block-Hadamard
  rotation of the activation rows. The vendored `gyro/tq_ref.*` is the
  normative byte-level format definition and the test oracle.

The MTP draft is the separate shared `Q8_0` artifact (`mtp-Qwen3.8-Flash-Next-
shared-Q8_0.gguf`); Gufo owns drafting with `mtp` / 7 draft tokens / 1 minimum.
The tokenizer, chat template, n-gram table and vision encoder are Gufo's.

## What this release does **not** preserve

The older copied-engine build in the local live lane had extra options that
the shared runtime cannot express:

* **No q8 KV cache option.** The shared Flash-Next executor uses F16 KV;
  `--cache-type-k` is not accepted here.
* **No expert streaming.** The routed experts are resident. `--expert-cache-
  bytes` is not accepted here.
* **No F16 mmproj sidecar.** Gufo's vision encoder requires BF16 weights; use
  `mmproj-BF16.gguf`. The model's BF16 projector works; a nearby F16-only
  projector file is not a substitute.

These are not regressions of the community release: they are capabilities the
older private engine had, which the shared Gufo runtime does not expose.

## Build / serve

Configure Gufo with this directory as an extension source, then serve with
the Gyro GGUF, the Q8_0 MTP draft and the BF16 projector:

```
gufo serve \
  --model Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf \
  --mtp-model mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf \
  --mmproj mmproj-BF16.gguf \
  --port 5919
```

The provider id is `flash-next-gyro-m` and the GGUF key is
`gguf:qwen4exp-gyro` (distinct from the built-in `gguf:qwen4exp`).

## Tests

* `flash_next_gyro.codec` — vendored codec goldens and Hadamard round trip.
* `flash_next_gyro.trellis_ops` — GPU trellis gate/up and down vs. the scalar
  reference decoder.
* `flash_next_gyro.probe` — real-artifact probe and trunk binding; skipped
  unless `FLASH_NEXT_GYRO_MODEL` names the GGUF.

See `docs/VALIDATION.md` for the recorded build, test and serve evidence.
