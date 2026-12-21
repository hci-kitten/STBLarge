# Linux Vulkan Backend (`stbl/vk/`)

C++17 / Vulkan 1.3 compute / GLSL / `io_uring` `O_DIRECT` backend for running official `DeepSeek-V4.1-Flash-1214` (`deepseek_v41`) safetensors checkpoints on Linux GPUs without CUDA.

Tested on Apple M4 Max (`125 GiB` unified RAM, 40-core AGX GPU) running Arch Linux ARM (`7.3.0-1-57-ARCH aarch64`, page size `16384`) with Mesa `26.3.0-devel` (`git-ed8956b9e0`, Borealis Vulkan `1.4.363`, derived from Honeykrisp).

## What runs

- **Shared library integration (`stbl/libstbl-vulkan.so`)**: exports the `stbl/stbl.h` C API (`stbl_open`, `stbl_step`, `stbl_step_n`, `stbl_prefill`, `stbl_rollback`, `stbl_rollback_path`, `stbl_reset`, `stbl_close`, `stbl_draft`, `stbl_draft_lazy`, `stbl_draft_auto`, `stbl_draft_alt`, `stbl_draft_stats`, `stbl_state_size` / `stbl_state_save` / `stbl_state_load`, `stbl_cache_keys` / `stbl_cache_warm` / `stbl_cache_free_slots`) and registers as the `"vulkan"` row in `stbl/backends.py` (`stblarge run`, `stblarge serve`, `stblarge doctor`, `stblarge list`, `stbl/run.py`, and `scripts/bench_suite.py` via `--backend vulkan` or `STBL_BACKEND=vulkan`, or automatic selection when `stbl/libstbl-vulkan.so` is built for a `deepseek_v41` checkpoint).
- **CWD-independent runtime lookup**: `libstbl-vulkan.so` locates its compiled SPIR-V shaders (`stbl/vk/build/shaders/*.spv`) and Engram metadata (`stbl/meta/*.engram`) relative to its own library path via `dladdr` + `realpath`.
- **Full 40-layer `DeepSeek-V4.1-Flash-1214` text inference**: `510.31 GB` official safetensors checkpoint, exact published weight bits, no conversion or quantization.
- **26 GLSL Vulkan 1.3 compute shaders**: mHC Sinkhorn / apply, RMSNorm, FP8 E4M3/E8M0 blockwise GEMV, MXFP4 split-layout indexed GEMV (specialized `NCOL` variants), BF16 GEMV + `VK_KHR_cooperative_matrix` BF16 8x8x8 GEMM, plain + YaRN RoPE, DSA ratio=2 compression + indexer + sparse attention with sinks, Engram SSD `pread` + gating, fused clamped SwiGLU + FP8 activation quantization, and `sqrt(softplus)` top-6 routing.
- **Sharded `< 4 GiB` Vulkan expert cache (`VkExpertPool`)**: respects `maxStorageBufferRange`, sized dynamically from live `VK_EXT_memory_budget` headroom (`STBL_CACHE_HEADROOM_GIB`, `STBL_CACHE_RESERVE_GIB`, `STBL_CACHE_MAX_GIB`) after resident non-expert weights and KV cache are allocated, with `VK_EXT_external_memory_host` support when available and `ev_freq` LRU-tail eviction.
- **Persistent priority `io_uring` `O_DIRECT` expert loader (`VkIoCoord`)**: `QD64`, 2 MiB pieces, 96-slot bounce pool, 4 parallel copy threads, demand preemption over lookahead prefetch, and async GPU hit-before-wait overlap.
- **Official 3-block DSpark dynamic speculative decoding**: enabled via `STBL_DSPARK=1` (or `--spec` / `--spec-fixed N` in `stbl/vk/ds_cli`) with exact KV/compressor/Engram rollback on partial accept or EOS boundary, plus `STBLSES2` v3 session state save/load and non-evicting expert cache warm.

## What is not supported

- Models other than `deepseek_v41` (`stbl/backends.py` restricts the `"vulkan"` row to `("deepseek_v41",)`, and `stbl_open` rejects other `model_type` values before allocating GPU memory).
- Vision/image inputs (`stbl_dsv_has_vision` returns `0`; `stbl_dsv_encode` and `stbl_dsv_prefill` with `n_img > 0` return `-1`).
- Head screening (`stbl_head_screen_mode` returns `0`), GPU-side candidate sampling (`stbl_sample_gpu` is omitted so `serve.py` samples from full fp32 logits on the host), runner-up draft leaves (`stbl_draft_leaf` returns `0`), `--parallel` multi-sequence concurrency (`stbl_conc_*`), and cluster mode (`stbl_cluster_*`).
- Non-Linux hosts and Vulkan drivers without Vulkan 1.3 compute, `VK_KHR_shader_float16_int8` / `VK_KHR_8bit_storage` / `VK_KHR_16bit_storage`, or `liburing`.

## Prerequisites

- Linux with `io_uring` support and `liburing` development headers (`-luring`).
- C++17 compiler (`g++`, tested with GCC `16.1.1`).
- Vulkan 1.3 loader/headers (`-lvulkan`), `vulkaninfo` (`vulkan-tools`, recommended for `stblarge doctor` and backend probing), and `glslangValidator` (tested with `11:16.6.0`). Optional `VK_KHR_shader_bfloat16` / `VK_KHR_cooperative_matrix` support in `vk_runtime.cpp` is guarded at compile time (`make -C stbl/vk lib` builds with Vulkan 1.3 headers; `vk_kernel_test` Check 15 uses `GL_EXT_bfloat16` when built with newer `glslangValidator` / Vulkan 1.4 headers).
- Python 3.12+ with STBLarge's dependencies (`requirements.txt`).

## Build

Run from the repository root to build `stbl/libstbl-vulkan.so` and its SPIR-V shaders without touching `stbl/libstbl.so` (CUDA):

```bash
make -C stbl/vk lib
```

To also build the standalone verification binaries (`stbl/vk/build/vk_kernel_test` and `stbl/vk/build/ds_cli`):

```bash
make -C stbl/vk
```

All intermediate object files and SPIR-V shaders are kept under `stbl/vk/build/`, so CUDA (`make -C stbl`) and Vulkan (`make -C stbl/vk lib`) coexist in the same checkout.

## Running through `stblarge`

Check the host and Vulkan backend status:

```bash
stblarge doctor /path/to/DeepSeek-V4.1-Flash-1214
```

Run a prompt or start the HTTP server (`--backend vulkan` or `STBL_BACKEND=vulkan`, or automatic when only `stbl/libstbl-vulkan.so` is built):

```bash
stblarge run /path/to/DeepSeek-V4.1-Flash-1214 --backend vulkan -p "Write a hash table in C."
stblarge serve /path/to/DeepSeek-V4.1-Flash-1214 --backend vulkan
```

Direct standalone runner (`stbl/vk/run_ds.py` + `stbl/vk/build/ds_cli`) is also available for single-turn and multi-turn testing:

```bash
python3 stbl/vk/run_ds.py \
  --model /path/to/DeepSeek-V4.1-Flash-1214 \
  --spec --no-lookahead \
  --max-tokens 256 \
  --prompt "Write a hash table in C."
```

## Verification tests

Kernel, `io_uring` `O_DIRECT`, sharded expert pool, and 2-layer + MTP synthetic GPU-vs-CPU parity gate (no model weights required):

```bash
./stbl/vk/build/vk_kernel_test --spv-dir stbl/vk/build/shaders
```

Synthetic multi-shard end-to-end engine and C API test (verifies bit-identical output across 1-token baseline, batched prefill + lookahead, fixed-4 DSpark spec, dynamic DSpark spec + rollback, deterministic sampling, 2-turn interactive continuation including mid-spec EOS rollback, and `stbl/libstbl-vulkan.so` C API including `dladdr` shader lookup from `/tmp`, non-`deepseek_v41` rejection, cache warm, and `STBLSES2` session save/load round-trip; no model weights required):

```bash
python3 stbl/vk/test_ds_engine_synth.py
```

Real-weight 3-layer NumPy reference parity check against official `DeepSeek-V4.1-Flash-1214` shards (`embed.weight` + `layers.0..2`, including ratio=2 DSA `kv_source`/`index_source`):

```bash
python3 stbl/vk/test_real_layer_parity.py --model /path/to/DeepSeek-V4.1-Flash-1214 --layers 3
```

## Measured results

Measured on Apple M4 Max (`125 GiB` unified RAM, Arch Linux ARM `7.3.0-1-57-ARCH aarch64`, page size `16384`, Mesa `26.3.0-devel git-ed8956b9e0` Borealis Vulkan `1.4.363`) with the official `DeepSeek-V4.1-Flash-1214` checkpoint (`510.31 GB`):

- `vk_kernel_test`: 21/21 checks pass (441.4 GiB/s measured GPU streaming bandwidth on 1 GiB buffer).
- `test_ds_engine_synth.py`: all 6 CLI modes + mid-spec EOS rollback pass bit-identically (and exercises `stbl/libstbl-vulkan.so` C API, `dladdr` shader lookup, cache warm, and `STBLSES2` session save/load round-trip).
- `test_real_layer_parity.py --layers 3`: `maxAbs=0.000e+00`, `h_cos=0.99983–0.99999` against independent float64 NumPy reference across 3 real layers.
- Full 40-layer `DeepSeek-V4.1-Flash-1214` (`c-hashtable` prompt, `1024`-token cap, `--spec --no-lookahead`, greedy):
  - **Decode:** `9.70 tok/s` (`994` decode steps in `102.43 s`), `90.63%` expert cache hit rate, `273.3 MiB/tok` SSD demand (`265.26 GiB` total), DSpark `95.2%` acceptance (`5.37 tok/round`), `12.89 ms` total Engram time.
  - **Prefill:** `3.72 tok/s` (`37` prompt tokens in `9.94 s`).
  - **Determinism:** `995/995` output tokens bit-identical across runs.
