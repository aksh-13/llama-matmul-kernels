# Project context: llama-matmul-kernels

Handoff file for an agent with no prior knowledge of this project. It is meant to stand on its own. If you have the repo, the source files and CSVs are authoritative. Written 2026-12-23 against commit `2567f3c`.

## 1. What this is

A GPU kernel study of one matrix multiply, the gate projection in Llama-3.1-8B's MLP block:

```
out = x @ W_gate
x: [M, 4096]    W_gate: [4096, 14336]    out: [M, 14336]
bf16 inputs and output, fp32 accumulation
```

The kernel is written five times (three in Triton, two in Gluon, Triton's lower-level sibling) and compared with `torch.matmul`, which calls cuBLAS. It is a learning and benchmarking project, not a library. Inputs are random tensors, not real Llama weights.

M is the number of rows of `x`. In an LLM this corresponds to tokens processed together: M = 1 resembles decoding one token, large M resembles prefill. Measured values: 1, 16, 128, 512, 4096.

- Versions: torch 2.14.1 (CUDA 13.2 build), triton 3.8.0, pytest 9.2.0, Python 3.12.
- Hardware: one rented RTX 4090 (a 48 GB variant) and one rented H100 NVL (94 GB). The development machine is a Mac, which cannot run the kernels.
- The README calls the project `llama-matmul-kernels`. The local folder and `sync.sh` still use the old name, `llama-matmul-triton`.

## 2. Why M matters

The roofline model says the best possible time is the larger of FLOPs / peak FLOP/s and bytes moved / peak bandwidth.

- FLOPs = 2 x M x 4096 x 14336
- Minimum bytes = 2 x (M x 4096 + 4096 x 14336 + M x 14336)
- W alone is 117.4 MB, so at small M the job is mostly reading W once.

| M | GFLOP | MB moved | FLOP/byte | Bound (both GPUs) | Best ms, 4090 | Best ms, H100 NVL |
|---|---|---|---|---|---|---|
| 1 | 0.12 | 117.5 | 1.0 | memory | 0.1165 | 0.0301 |
| 16 | 1.88 | 118.0 | 15.9 | memory | 0.1171 | 0.0303 |
| 128 | 15.03 | 122.2 | 123.1 | memory | 0.1212 | 0.0313 |
| 512 | 60.13 | 136.3 | 441.1 | compute | 0.1822 | 0.0720 |
| 4096 | 481.04 | 268.4 | 1792.0 | compute | 1.4577 | 0.5757 |

Peaks used:

| GPU | Bandwidth | Dense bf16 | Confidence |
|---|---|---|---|
| RTX 4090 | 1008 GB/s | 330 TFLOP/s | bf16 is an estimate (4 x the fp32 spec) |
| H100 NVL | 3900 GB/s | 835.5 TFLOP/s | Written from memory, not re-checked. The rental host's own test measured about 3391 GB/s |

## 3. Files

| File | Role |
|---|---|
| `v1_basic.py` ... `v5_gluon_hopper.py` | The kernels. Each exposes `matmul(x, w) -> out` |
| `gpu_specs.py` | Peak specs per GPU and device detection. An unknown GPU raises an error; the `GPU_SPEC` env var overrides |
| `roofline.py` | Roofline predictions. Also defines `K`, `N` and `M_VALUES` for the whole project |
| `test_matmul.py` | Correctness against `torch.matmul`. Also defines the `KERNELS` list that `bench.py` uses |
| `bench.py` | Timings to `results/bench_<gpu>.csv` |
| `dump_ir.py` | Saves the TTIR, TTGIR and PTX of v3 only to `ir/<gpu>/` |
| `plot.py` | Draws `results/speed_vs_torch.png` from the CSVs. No GPU needed |
| `sync.sh` | rsync between the Mac and the GPU box. `pull` brings back only `results/` and `ir/` |
| `README.md`, `RESULTS.md` | Overview, and the full tables and analysis |

`results/` also holds the roofline CSVs, the tuned configs, and three H100 repeat runs (`_repeat1` to `_repeat3`).

## 4. The kernels

Shared structure: cut the output into BLOCK_M x BLOCK_N tiles and run one GPU program per tile. Each program walks K in steps of BLOCK_K, loads a piece of `x` and a piece of `W`, multiplies them on the tensor cores into an fp32 accumulator, rounds to bf16 and stores. The core of the Triton version:

```python
acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
for k in range(0, tl.cdiv(K, BLOCK_K)):
    x = tl.load(x_ptrs, mask=..., other=0.0)
    w = tl.load(w_ptrs, mask=..., other=0.0)
    acc = tl.dot(x, w, acc)
    x_ptrs += BLOCK_K * stride_xk
    w_ptrs += BLOCK_K * stride_wk
tl.store(out_ptrs, acc.to(tl.bfloat16), mask=m_mask & n_mask)
```

**v1, basic.** Triton, fixed 64x64x32 tiles, 2D program grid.

**v2, grouped.** Same block sizes, but a 1D grid with a hand-written id-to-tile mapping. It walks `GROUP_M = 8` tile rows at a time, column by column, so nearby programs share W data in L2.

**v3, autotuned.** v2's body plus `@triton.autotune`, keyed on (M, N, K), over 138 configs: 23 tile shapes x 6 schedules (warps 4 or 8, stages 2 to 4). Tiles much taller than M are pruned. The smallest BLOCK_M is 16. `GROUP_M` stays at 8 and is not tuned. Winners are cached on disk.

**v4, Gluon.** The same algorithm with the compiler's hidden decisions written by hand: tensor layouts, explicit shared-memory buffers, and a fill / steady / drain load pipeline with `NUM_BUFFERS` slots. Uses `cp.async` loads and `mma.sync`. It has no mask on K, so K must be a multiple of 128.

**v5, Gluon for Hopper.** H100/H200 only. TMA loads through tensor descriptors, one mbarrier per buffer slot, and `wgmma` reading operands directly from shared memory. TMA handles out-of-range rows and columns, so there are no masks. A warp group covers 64 rows, so BLOCK_M is at least 64. Needs contiguous inputs and K a multiple of 128. Importing it calls `triton.set_allocator`, which is a global side effect.

### Tuned configs

BLOCK_M x BLOCK_N x BLOCK_K, warps, then stages (v3) or buffers (v4, v5):

| M | v3 on 4090 | v3 on H100 | v4 on H100 | v5 on H100 |
|---|---|---|---|---|
| 1 | 16x64x64, 4, 4 | 16x128x128, 4, 4 | 16x128x128, 8, 3 | 64x256x64, 4, 4 |
| 16 | 16x128x64, 4, 4 | 16x128x128, 4, 3 | 16x128x128, 4, 3 | 64x128x64, 4, 4 |
| 128 | 64x256x32, 8, 3 | 128x128x64, 8, 4 | 128x128x64, 4, 4 | 128x128x128, 4, 3 |
| 512 | 64x128x32, 4, 3 | 128x256x64, 8, 4 | 128x256x64, 8, 2 | 128x256x64, 8, 2 |
| 4096 | 256x128x32, 8, 3 | 128x256x64, 8, 4 | 128x128x32, 4, 2 | 128x256x128, 8, 2 |

## 5. Results

"vs torch" is torch time / kernel time on the same GPU, so above 1.00 is faster than cuBLAS. Each GPU was tuned separately; do not compare the two tables with each other.

**RTX 4090, one run**

| M | torch ms | v1 | v2 | v3 |
|---|---|---|---|---|
| 1 | 0.1505 | 0.87x | 0.87x | 0.88x |
| 16 | 0.1741 | 1.01x | 1.00x | 1.01x |
| 128 | 0.1842 | 1.03x | 1.02x | 1.05x |
| 512 | 0.4207 | 0.96x | 0.95x | 1.15x |
| 4096 | 2.8344 | 0.85x | 0.81x | 1.03x |

**H100 NVL, range over four runs (torch ms is from the first run)**

| M | torch ms | v3 | v4 | v5 |
|---|---|---|---|---|
| 1 | 0.0487 | 1.05-1.06x | 1.06-1.08x | 0.94-0.95x |
| 16 | 0.0493 | 1.06-1.07x | 1.07-1.08x | 0.97-0.98x |
| 128 | 0.0503 | 0.92-0.93x | 0.71-0.75x | 0.93-0.94x |
| 512 | 0.1380 | 0.93-0.97x | 0.62-0.63x | 0.83-0.86x |
| 4096 | 1.1136 | 0.91-0.97x | 0.66-0.69x | 0.90-0.95x |

v1 and v2 on the H100 run at 0.45-0.72x across all sizes.

### Findings

- On the 4090, v3 matches or beats cuBLAS at four of five sizes and is 12% slower at M = 1.
- On the H100, v4 is the fastest kernel at M = 1 and 16, narrowly ahead of v3. No version beats cuBLAS at M >= 128.
- v4 falls behind v3 at M >= 128 on the H100. The saved PTX shows Triton compiled v3 to `wgmma` at those sizes, while v4 uses the older `mma.sync`. At M = 1 and 16 both use `mma.sync`.
- v5 is 1.26-1.38x faster than v4 at M >= 128 across the four runs. It is level with v3 at M = 128, slightly behind at 4096, and clearly behind at 512, for unknown reasons.
- v5 is weaker at small M because its smallest tile has 64 rows, so M = 1 is 63 rows of padding.
- v2 did not help on the 4090. On the H100 at M = 4096 it is 11-13% faster than v1 in every run. The README and RESULTS.md do not mention this.

PTX instruction counts, H100, tuned M = 4096 kernels:

| Kernel | Loads | Tensor-core multiply |
|---|---|---|
| v3 | 48 `cp.async` | 4 `wgmma` |
| v4 | 16 `cp.async` | 128 `mma.sync` |
| v5 | 4 TMA | 16 `wgmma` |

These are counts in the program text, not executed counts, and the kernels use different tile sizes.

## 6. Method

- **Timing:** `triton.testing.do_bench` with warmup=50, rep=200, median. Per RESULTS.md it flushes L2 before each run and uses CUDA events. Compilation and tuning happen before the timed region.
- **Correctness:** `assert_close` against `torch.matmul`, with rtol = 2 x 2^-7 (two bf16 steps) and atol = 1e-2. The atol is that loose because cuBLAS itself was less accurate at M = 128.

## 7. How far to trust it

- "vs torch" is the reliable metric. "% of roofline" depends on the uncertain peaks in section 2.
- The 4090 has a single run, with stated variation of 1-3%, so small differences there are weak evidence.
- The H100 repeats measure timing noise only if the cached tuner winners were reused, which is the default behaviour of the code. They say little about tuning noise.
- No profiler was run. Explanations of why something is faster come from timings and from reading PTX.
- Claims in the docs with no saved data: the `GROUP_M` sweep, "all 25 tests pass", v4 being bit-identical to torch, and the async-wgmma experiment (0.90x at M = 512, 0.85x at M = 4096, not adopted).

## 8. Known issues, none fixed yet

1. `matplotlib` is missing from `requirements.txt`, but `plot.py` needs it.
2. The docs omit that v2 helps on the H100 at M = 4096.
3. `dump_ir.py` covers only v3, so the committed v4 and v5 dumps cannot be reproduced with it.
4. The docs give v5 over v4 as 1.29-1.38x, which is the first run only. All four runs give 1.26-1.38x.
5. The chart footnote gives v1/v2 on the H100 as 0.46-0.72x. The low end across all runs is 0.45x.
6. The install command in `RESULTS.md` omits the CUDA 13.2 index URL that the README has.
7. The rename to `llama-matmul-kernels` is incomplete.

## 9. Not done

The fused MLP `silu(x @ W_gate) * (x @ W_up)`, persistent kernels, warp specialization, split-K, and profiling the v5 gap at M = 512.

## 10. Running it

Needs an NVIDIA GPU, except for `plot.py`.

```
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
pip install matplotlib      # missing from requirements.txt
python gpu_specs.py
python roofline.py
python v3_autotuned.py
python v4_gluon.py
python v5_gluon_hopper.py   # H100/H200 only
pytest -v test_matmul.py
python bench.py
python dump_ir.py
python plot.py
```

To add a kernel, create a file exposing `matmul(x, w)` and add its module name to `KERNELS` in `test_matmul.py`. Tests and the benchmark both pick it up from there; the chart needs an entry in `STYLE` and `PANELS` in `plot.py`.
