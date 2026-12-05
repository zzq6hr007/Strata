# Qwen4-35B-A3B on the q4_lite build: MTP drafter fix

This branch carries a working set of changes on top of upstream **Strata v0.2.25** that make
**Qwen4-35B-A3B** (Unsloth UD-Q4_K_XL, architecture `qwen4exp`) and its built-in MTP
("nextn") drafter run correctly on the **q4_lite** compiled geometry
(2048-wide trunk, 40 layers, 256 experts) on a **Radeon 8060S (gfx1151, Windows, HIP)**.

> Validated setup on the target hardware — AMD Ryzen AI Max+ 395, its 96 GB UMA carve-out,
> toolchain, model pipeline and troubleshooting — is documented end to end in
> [AMD-395-GFX1151.md](AMD-395-GFX1151.md) ([中文](AMD-395-GFX1151.zh-CN.md)).

## Root cause of the dead MTP drafts

`engine/src/kernels/cuda/rdna_gr.cu` (the Wave32 DPP hyper-connection read) was written for
the Flash-Next geometry and hardcoded `N = 2560`, `HC = 4`, `LR = 320`.

The trunk masks the bug: with `STRATA_HC_Q8=1` (the Strix Halo default) its reads take the
packed-q8 path and never reach this kernel.  The MTP drafter, however, supplies BF16
down/up weights, and with `STRATA_HIP_FAST_DEC=1` (on by default for gfx1151 on Windows)
those reads are captured by the RDNA kernel.  With the wrong N/LR it normalized the wrong
slices and every draft was garbage — acceptance 4.2%, decode *slower* with MTP than without.

## The fix

`rdna_gr.cu` now derives its geometry from `strata::core::kCompiledGeometry`
(`n_embd`, `hc`, `hc_lr`) with `static_assert`s, and the up-body unrolls use
`UROW = LR / 32` instead of the literal 10.  After this, every stage of the draft layer
matches a CPU reference (see `terminal/tools/mtp_stage_ref.py`): embeddings, both
hyper-connection reads, router ids, expert parts, the shared expert, the final mixer and the
output head.

Result on one 8060S (128 GB UMA, int8 KV, 256K context):

| | before | after |
|---|---|---|
| drafts accepted, `--spec 3` | 4.2% | **64.7%** |
| decode, Qwen4-35B-A3B UD-Q4_K_XL | 53.4 tok/s (no MTP) | **75.8 tok/s** |
| two concurrent requests | — | 45.2 tok/s each, **90.3 tok/s** aggregate |
| 57.5K / 102.9K-token needle recall | — | both exact (prefill ~1025–1065 tok/s) |

## Supporting changes

| File | Change |
|---|---|
| `terminal/tools/strata_tokenizer.py` | map the `qwen4` pre-tokenizer label to the `qwen35` split rule (same 248,320-token vocab and merges) |
| `terminal/tools/make_profile.py` | parameterized layer count (`--n-layer`; upstream default 48, use 40 for q4_lite) |
| `engine/src/core/mtp.cpp` | `STRATA_MTP_STAGE_DUMP=<file>`: one-shot capture of the draft layer's stage buffers, with a text segment table (measurement only; inert otherwise) |
| `engine/src/program/generate.cpp` | `STRATA_MTP_TOKTRACE=<file>` and `STRATA_MTP_DUMP_R=<file>`: per-round draft/verifier traces (measurement only; inert otherwise) |
| `terminal/tools/qwen4_split_gguf.py` | convert the Unsloth GGUF to the q4_lite layout: split the fused tensors, drop blk.40, block_count 41 -> 40 |
| `terminal/tools/qwen4_mtp_rt.py` | build the drafter runtime dir (`dense.bin`, `experts.bin`) from Qwen4's in-file MTP block (blk.40) |
| `terminal/tools/mtp_stage_ref.py` | CPU reference that walks a stage dump and prints the relative error of every stage |

## Building

```sh
cmake --preset <your HIP preset> -DSTRATA_GEOMETRY=q4_lite
ninja strata.exe   # or cmake --build <dir>
```

The numbers above were produced with the Windows HIP toolchain (ROCm 10.3, gfx1151).

## Running (shape of the flags used here)

```sh
strata.exe --serve --pack <pack> --native <shard1.gguf> --ple-gguf <shard2.gguf> \
  --expert-profile <profile.bin> --mtp <rt-dir> --mtp-hnorm stream --expert-cache 10240 \
  --mmap-experts --prefill auto --spec 3 --spec-min-p 0.0 --max-context 262144 \
  --batch 2 --batch-mtp --conversation-cache-mib 4096 --kv int8 --vram-reserve-mib 256
```

with `STRATA_UMA_REGISTER=1 STRATA_IGPU_PROMPT_SET=1 STRATA_STAGE_PIN=0 STRATA_MTP_FULL_HEAD=1`.

## Scope

Only the files listed above differ from upstream v0.2.25.  The trunk kernels, loader,
sampling and the server are untouched.

Upstream project: https://github.com/Niko1221/Strata (MIT License — kept in place here).
