# Validation record (thin extension)

> Historical bring-up record. It predates TQ3/TQP5–7, steering, prefill
> optimizations and the custom KV8 branch. Current performance and accuracy
> measurements are in [`PERFORMANCE.md`](PERFORMANCE.md).

Build host: `/home/sam/projects/repos/gufo-thin` at upstream main `00fd89c`,
HIP build `build/gpu-test` targeting `gfx1151` with ROCm 7.2.4. Extension:
`/home/sam/projects/repos/gyro-gufo-thin`, branch `feat/shared-runtime`.

## 1. Build

```
cmake -S . -B build/gpu-test \
  -DGUFO_EXTENSION_DIRS=/home/sam/projects/repos/gyro-gufo-thin
ninja -C build/gpu-test gufo
```

`ninja` exited 0. Gufo discovered `flash_next_gyro` as an unshipped extension
and included it beside `qwen38_flash_next`. The only diagnostics from this
extension were warnings already present in the vendored Gyro kernel
(sign-compare in `NextMembers`) and a missing-initializer note in the provider
struct literal. No errors.

## 2. ctest

```
FLASH_NEXT_GYRO_MODEL=/home/sam/projects/models/llm/qwen3.8-flash-next-gyro/Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf \
  ctest --test-dir build/gpu-test -R flash_next_gyro --output-on-failure
```

Result: **3 passed, 0 failed, 0 skipped**.

* `flash_next_gyro.codec` — vendored `tq_ref` goldens (34-byte block,
  2560-wide row = 680 bytes, fixed decode values) and Hadamard round trip.
* `flash_next_gyro.probe` — real Gyro-M GGUF probe and trunk binding; all
  routed expert tensors carry `TQ2_T` format state and Hadamard signs. The
  test skips (77) when `FLASH_NEXT_GYRO_MODEL` is unset; an explicit run
  without the variable recorded 2 passed, 1 skipped.
* `flash_next_gyro.trellis_ops` — GPU gate/up and down kernels against the
  scalar decoder with rotated inputs, on `gfx1151`.

## 3. Serve smoke (real artifacts)

Own `gufo serve` on port 5919, started and stopped for this test only; no
llama-swap, live binary or port 8234/5806 was touched.

```
./build/gpu-test/gufo serve llm -p 5919 -c 4096 --speculative mtp \
  -m /home/sam/projects/models/llm/qwen3.8-flash-next-gyro/Qwen3.8-Flash-Next-Gyro-M-TQ2_0.gguf \
  --mtp-model /home/sam/projects/models/llm/qwen3.8-flash-next/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf \
  --mmproj /home/sam/projects/models/llm/qwen3.8-flash-next/mmproj-BF16.gguf
```

The loader reported `vision_prepared` (BF16 projector, 903,984,064 resident
bytes), `model=Qwen3.8-Flash-Next Gyro-M`, `speculative=mtp draft_limit=7`,
and `event=listening address=http://127.0.0.1:5919`. A chat completion for
"Reply with only the exact phrase: GYRO THIN OK" returned

```json
{"role":"assistant","content":"GYRO THIN OK","finish_reason":"stop"}
```

with `draft_accepted=29 draft_proposed=35` (82.9% acceptance) and 68.6 decode
tokens/s. The server log contains **zero** HIP/loader errors. The process was
stopped and port 5919 was verified free afterwards.

## Known scope limits

The shared Flash-Next runtime has no q8 KV cache and no expert-streaming
hook, and its vision encoder requires BF16 projector weights. This release
therefore uses F16 KV, resident experts and `mmproj-BF16.gguf`; the older
copied-engine build's `--cache-type-k` and `--expert-cache-bytes` remain only
in that local live lane. MTP is the separate Q8_0 draft artifact, with Gufo
owning drafting (`mtp`, 7 max / 1 min draft tokens).

## Independent verification

The release was rechecked before publication: `ctest --test-dir
build/gpu-test -R flash_next_gyro` with `FLASH_NEXT_GYRO_MODEL` set reported
3/3 passing; a second serve on port 5920 returned `GYRO THIN VERIFIED`
(`finish_reason=stop`, 27/34 drafts accepted) with no HIP or loader errors.
