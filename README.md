# MindCell

[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-Tifei%2FMindCell--350M-yellow)](https://huggingface.co/Tifei/MindCell-350M) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Unifying Local Attention and Associative Memory in a Single Hyperspherical Residual Block**

![MindCell Architecture Overview](assets/fig0_architecture.png)

MindCell presents two complementary contributions:

1. **Single-Sublayer Hyperspherical Architecture (No Separate FFN, No `ShortConv1d`, No Mixing-Core Activations)**: Every MindCell layer applies one normalized channel-wise update on the unit $L_2$ hypersphere combining local sliding-window attention (`W = 32`), an `O(1)` **read-before-write** Householder-like WY-Delta associative state (`S`, shared Q/K projections with `shift=1` one-step write-key alignment `k_t = q_{t-1}`), and an activation-free cubic trilinear mixing core (`u * v * (1 + d_g)`). Constant per-sequence persistent state at 350M is **`9.09 MiB`** (`3.00 MiB` BF16 `W=32` local KV + `6.00 MiB` FP32 `S` + `0.09 MiB` FP32 `k_prev`), streaming to `64K` tokens on an 8GB laptop GPU (`1,221 MiB` peak VRAM).
2. **Transferable Read-Before-Write Mechanism (`GDN-D`) & Single-Factor Controls**: Inserting convolution-free (`NoConv`, dropping coupled `ShortConv1d+SiLU`) shared-QK **read-before-write** `shift=1` (structurally eliminating same-step read-back) into standard Euclidean two-sublayer Gated DeltaNet (`GDN-D`) strictly cuts parameters while improving PPL, long-range `S` utilization, and throughput across `50M × 75M` (3 seeds: `-16.2%` PPL, `-2.15M` params), `125M × 64M` (`-18.8%`, `-7.19M`), and full-scale `350M × 1.0B` (`327.2M`, `-25.5M` params, Held-out-28 8K `26.399` vs `27.577`, `2.1–2.5x` higher `S-only` gain, `+21%` faster training, `+40%` faster `64K` decode at `91.8 tok/s` in `6.09 MiB`). Exact zero-parameter-diff controls (`C` vs `H`) further isolate step-0 Q/K initialization alignment (`-6.6%` at 50M, `p=0.0027`; `-8.7%` at 125M) and a coupled `ShortConv1d+SiLU` vs. state-utilization trade-off (`D` vs `I`).
3. **Custom Hardware-Friendly Triton Kernels**: Five backbone `torch.library.custom_op` operators (`wy_delta_read_first_triton`, `local_window_attn_triton`, `fused_sphere_geodesic_update`, `fused_l2_normalize`, `fused_trilinear_hgb_gate` — linear projections run via cuBLAS GEMMs), a fused decode kernel (`assoc_step_one_triton`), and autograd-wrapped chunked cosine cross-entropy (`fused_chunked_cosine_ce`).

---

## Summary of Reported Results (`350M x 1.0B` Unique Tokens, Six Models)

All six `350M` models share the GPT-2 BPE tokenizer (`50,304` padded vocab) and identical C2 4-domain training stream (`1,000.08M` unique tokens trained, `T = 2048`, `seed = 2026`). Five iso-parameter architectures match unique parameters within `0.14%` (`352.6M–353.1M`), while transferred **`GDN-D`** uses the exact Pure GDN recipe with `327.21M` parameters (`-25.47M` / `-7.22%` from dropping `W_k` and `ShortConv1d`).

![Per-Scale Validation PPL, Extra-Context Gain, and 350M Held-Out Evaluation](assets/fig1_scaling_and_clean_test.png)

### 1. Held-Out 4-Domain & `8K` Language Modeling (`350M x 1.0B`, RTX 5090)

| Model (`350M x 1.0B`) | Architecture Type | Orig Val4 ↓ | **Held-out 4-Dom (444 / 410 strict)** ↓ | Orig `8K` (32 docs) ↓ (`G_ctx`) | **Held-out `8K` (28 docs)** ↓ | Train Speed (5090) |
|---|---|---:|---:|---:|---:|---:|
| **`MindCell` (Ours, 353M)** | 1-sublayer, no sep. FFN, `O(1)` | `8.537` | `10.353` / `10.264` | **`22.00`** (`+26.0`) | `26.645` | `52,040 tok/s` |
| **`GDN-D` (Transfer, 327M)** | 2-sublayer GDN, NoConv, Shared-QK, `shift=1` | `8.484` | `10.349` / `10.236` | `22.12` (`+12.3`) | **`26.399`** | **`58,236 tok/s`** |
| `Gated DeltaNet (Pure, 353M)` | 2-sublayer, `d_ff=2880` SwiGLU, no SWA | `8.494` | `10.390` / `10.284` | `22.72` (`+5.4`) | `27.577` | `48,130 tok/s` |
| `nGPT-Llama` (Full Attn, 353M) | 2-sublayer Full Attn + Hypersphere | **`8.326`** | **`10.068`** / **`9.967`** | `28.99` (`Last-2K: 21.60`) | `34.139` (`Last-2K: 26.312`) | `52,106 tok/s` |
| `Modern Llama` (Full Attn, 353M) | 2-sublayer Full Attn + RoPE + SwiGLU | `8.779` | `10.584` / `10.446` | `35.06` (`-429.0`) | `40.919` | `53,390 tok/s` |
| `Gated DeltaNet + SWA` (353M) | 2-sublayer Parallel W=32 SWA + DeltaNet | `8.909` | `10.926` / `10.810` | `24.24` (`+0.2`) | `29.330` | `43,932 tok/s` |

- **Main-Table-Consistent Paired Bootstrap 95% CIs (`rival - MindCell`, `> 0` favors MindCell; token-weighted within domain, equal across 4 domains, 10,000 resamples)**:
  - Held-out 4-Domain (444 docs / 410 strict `stride=1` cross-val & internal deduped subset): vs `Modern Llama` `+22.12 [+16.49, +28.17]` / `+17.62 [+10.48, +26.22] mnat/tok`; vs `GDN+SWA` `+53.93 [+47.98, +59.75]` / `+51.85 [+45.36, +57.58]`; vs `Pure GDN` `+3.57 [-1.55, +8.38]` / `+1.96 [-3.69, +6.99]`; vs `GDN-D` `-0.32 [-3.73, +3.12]` / `-2.65 [-6.90, +2.20]`; vs `nGPT` `-27.90 [-33.19, -22.59]` / `-29.33 [-36.64, -21.10]`. (`GDN-D - Pure GDN`: `-3.90 [-8.28, +0.71]` on 444 docs; `-4.61 [-9.73, +1.34]` on 410 strict.)
  - Held-out `8K` (28 docs; 0 cross-val and 0 internal `stride=1` 16-gram overlaps): `MindCell` beats `Pure GDN` by `+34.37 [+9.84, +59.78] mnat/tok` (`+17.29` Last-2K + `+17.08 [+9.90, +25.14]` `G_ctx`); `GDN-D` beats `Pure GDN` by `-43.64 [-66.10, -22.07] mnat/tok` (`t = -3.89`) and statistically ties `MindCell` (`-9.27 [-29.19, +9.39]`; Val-40: `+6.02 [-10.99, +22.91]`). Against `nGPT` truncated to its `2K` window (`26.312` Held-out-28; `22.019` Val-40), paired differences vs both `MindCell` and `GDN-D` span zero (`-12.59 [-40.70, +14.75]` and `-3.32 [-32.14, +26.12]` on Held-out-28).
- **Overlap Screening Disclosure**: Training-test overlap was screened using strided 16-gram matching (`stride=8` short, `stride=16` long) skipping windows with `<8` distinct tokens. Exhaustive `stride=1` verification was available for validation-test and internal test overlap only (exact `stride=1` keep indices in `results_sanitized/strict_410_keep_indices.json`).
- **Training Throughput Note**: `GDN-D` trains `+21.0%` faster than `Pure GDN` (`58,236` vs `48,130 tok/s`, `19.15` vs `21.05 GiB` VRAM) under the identical `4x32` recipe. `MindCell` (`52,040 tok/s`) vs `Pure GDN` reflects reported configs differing in micro-batch (`8x16` vs `4x32`), fused chunked cosine CE vs full logits+CE, and sequence padding (`2048` vs `2080`).

### 2. Official EleutherAI `lm-eval` (`v0.4.13`, Zero-Shot 9 Tasks, `350M`)

`Mixed8` uses `acc_norm` on ARC-C, HellaSwag, OpenBookQA and `acc` on the other five tasks; `AllAcc8` uses raw `acc`; `PrefNorm8` uses `acc_norm` whenever defined.

| Model (`350M x 1.0B`) | SciQ | ARC-E | ARC-C* | PIQA | HS | WG* | BoolQ* | OBQA | **Mixed8** | **AllAcc8** | **PrefNorm8** | **LAMBADA ↑** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MindCell` (Ours, 353M)** | **74.10** | 48.74 | **25.26** | 60.99 | 29.61 | 52.25 | 60.09 | 31.00 | 47.75% | 45.30% | **46.03%** | 19.00% (260.6) |
| **`GDN-D` (Transfer, 327M)** | 72.10 | 49.28 | 23.81 | 61.70 | 29.70 | 50.91 | **62.14** | **31.60** | 47.65% | 45.16% | 45.88% | 17.54% (267.9) |
| `Gated DeltaNet (Pure, 353M)` | 73.10 | 49.03 | 23.89 | **62.19** | **29.98** | 52.09 | 61.28 | **31.60** | **47.90%** | 45.46% | 45.90% | 19.27% (194.0) |
| `nGPT-Llama` (Full Attn, 353M) | 73.60 | **49.54** | 24.74 | 61.92 | 29.84 | 51.38 | 62.11 | 29.60 | 47.84% | **45.47%** | 45.61% | **21.99% (183.9)** |
| `Gated DeltaNet + SWA` (353M) | 70.70 | 46.84 | 24.83 | 61.15 | 29.78 | **53.20** | 61.35 | 29.40 | 47.16% | 44.69% | 45.26% | 17.87% (254.7) |
| `Modern Llama` (Full Attn, 353M) | 73.00 | 46.97 | 22.10 | 61.04 | 29.35 | 51.85 | 61.96 | 27.80 | 46.76% | 44.76% | 44.73% | 20.92% (236.0) |

### 3. Iso-Parameter Ablations & Write-Key Offset Sensitivity (`50M x 32M x 3 Seeds`, Local 3-Domain Val)

![Iso-Parameter Ablations and Write-Key Offset Sensitivity](assets/fig2_causal_ablation_50m.png)

All six configurations remain within `0.1%` of the full model (`51.33M–51.39M`, max-min span `0.104%`, `0.00` causal leak). Shift-0 and shift-2 models were initialized from reconstructed same-seed reference weights (`max|ΔW_0| = 0.00`), while shift-1 uses the paired full-model runs:

| Variant | Local 3-Dom Val PPL (3-Seed) ↓ | Degradation Δ vs Full | Paired t (`df=2`, uncorrected) | Two-Sided p |
|---|---:|---:|---:|---:|
| **`Full MindCell (shift=1)`** | **`33.088 ± 0.234`** | Baseline | — | — |
| `HGB -> iso-param SwiGLU (h=788)` | `33.876 ± 0.474` | `+0.789 ± 0.534` *(3/3 directional)* | `+2.56` | `0.125` |
| `Remove W=32 Local Attn (r=912)` | `34.351 ± 0.377` | `+1.263 ± 0.558` *(3/3 directional)* | `+3.92` | `0.059` |
| `Remove Assoc State S (r=784)` | `47.545 ± 0.376` | **`+14.458 ± 0.529`** (`+43.7%`) | **`+47.30`** | **`0.00045`** |
| **`Shift = 0` (`q_t -> v_t`, matched init)** | **`47.803 ± 0.775`** | **`+14.716 ± 0.786`** (`+44.5%`) | **`+32.44`** | **`0.00095`** |
| **`Shift = 2` (`q_{t-2} -> v_t`, matched init)** | **`42.791 ± 1.329`** | **`+9.703 ± 1.154`** (`+29.3%`) | **`+14.56`** | **`0.00468`** |
| `Hypersphere -> Euclidean` (`lr=1.5e-3`, RTX PRO 6000 ctrl vs `32.95 ± 0.54`) | `37.214 ± 0.513` | `+4.261 ± 1.051` | `+7.02` | `0.0197` |
| `Hypersphere -> Euclidean` (`lr=2.5e-3`, RTX PRO 6000 ctrl vs `32.95 ± 0.54`) | `37.291 ± 1.249` | `+4.337 ± 0.882` | `+8.52` | `0.0135` |

Replicating matched-init (`max|ΔW_0| = 0.00`) at **125M × 64M tokens** (`123.82M` params) reproduces the identical V-shaped valley: `shift=1` achieves `20.18` 2K PPL and `73.97` 8K PPL (Val-40 `S-only = +10.1`, `Wrong-S = +19.0 mnat`), whereas `shift=0` degrades to `28.06` (`+39.1%`) with inert 8K state (`S-only = -1.9`, `Wrong-S = +0.1`) and `shift=2` degrades to `23.30` (`+15.5%`, `S-only = +4.9`).

### 3.5. Generalization Beyond MindCell: Cross-Scale Transfer & Single-Factor Isolation in GDN

Moving convolution-free shared-QK read-before-write `shift=1` into standard Euclidean two-sublayer Gated DeltaNet (matched-kernel implementation, SwiGLU FFN, no `W=32`, fixed `d_ff` per scale). `Conv` (`A`/`I`) denotes GDN's coupled `ShortConv1d(k=4)+SiLU` block on Q/K/V; `NoConv` (`C`/`H`/`D`) removes both. `C` vs `H` has **exact 0 parameter difference** (`max|ΔW_0| = 0` outside `W_k`), isolating step-0 alignment `W_k(0) := W_q(0)`:

#### 50M × 75M (3 seeds `2026–2028`, `d_ff=1472`, Held-out-28 8K docs)

| Two-Sublayer GDN Variant (Matched-Kernel) | Params | 2K PPL ↓ | 8K PPL ↓ | `S-only` (mnat) | `S-only ΔΔ vs A` | `Wrong-S` (mnat) | `cos(W_q, W_k)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| A: Base GDN (Conv, Untied, `shift=0`) | `51.28M` | `24.27 ± 0.60` | `90.56 ± 2.72` | `-0.7 ± 2.3` | — | `+4.7 ± 1.2` | `+0.001` |
| C: NoConv, Untied-Rand, `shift=1` | `51.23M` | `22.11 ± 0.32` (-8.9%) | `79.81 ± 1.51` | `+7.1 ± 3.9` | `+7.7 ± 5.7` | `+17.9 ± 3.8` | `-0.019` |
| H: NoConv, TiedInit-only, `shift=1` | `51.23M` | `20.66 ± 0.20` (-14.9%) | `73.75 ± 0.83` | `+12.7 ± 0.8` | `+13.3 ± 2.6` | **`+22.9 ± 1.4`** | `+0.537` |
| **D: NoConv, Shared-QK, `shift=1`** | **`49.13M`** | `20.34 ± 0.17` (-16.2%) | **`72.46 ± 0.41`** | **`+13.7 ± 1.0`** | **`+14.4 ± 2.5`** | `+20.6 ± 1.9` | `1.000` |
| I: Conv, Shared-QK, `shift=1` | `49.16M` | **`19.87 ± 0.09`** (-18.1%) | `72.91 ± 0.28` | `+9.3 ± 1.0` | `+9.9 ± 1.6` | `+13.8 ± 1.7` | `1.000` |

#### 125M × 64M (`seed=2026`, `d_ff=2176`, Val-40 8K docs)

| Two-Sublayer GDN Variant (Matched-Kernel) | Params | 2K PPL ↓ | 8K PPL ↓ | `S-only` (mnat) | `S-only ΔΔ vs A` | `Wrong-S` (mnat) | `cos(W_q, W_k)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| A: Base GDN (Conv, Untied, `shift=0`) | `123.81M` | `23.27` | `85.37` | `+0.3` | — | `+2.1` | `-0.002` |
| C: NoConv, Untied-Rand, `shift=1` | `123.70M` | `22.90` (-1.6%) | `83.59` | `+8.9` | `+8.64 [+4.42,+13.07]` | `+15.9` | `+0.058` |
| H: NoConv, TiedInit-only, `shift=1` | `123.70M` | `20.92` (-10.1%) | `77.04` | `+9.8` | `+9.53 [+5.28,+14.05]` | `+21.0` | `+0.478` |
| **D: NoConv, Shared-QK, `shift=1`** | **`116.62M`** | `18.90` (-18.8%) | `69.13` | **`+16.2`** | **`+15.92 [+10.19,+21.90]`** | **`+24.2`** | `1.000` |
| I: Conv, Shared-QK, `shift=1` | `116.69M` | **`18.50`** (-20.5%) | **`68.46`** | `+6.3` | `+6.06 [+1.84,+10.15]` | `+14.4` | `1.000` |

#### 350M × 1.0B C2 stream (`seed=2026`, `d_ff=2880`, Held-out 444 & Held-out-28 8K)

| Two-Sublayer GDN Variant (Matched-Kernel) | Params | 2K PPL ↓ | 8K PPL ↓ | `S-only` (mnat) | `S-only ΔΔ vs A` | `Wrong-S` (mnat) | `cos(W_q, W_k)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| A: Pure GDN (Conv, Untied, `shift=0`) | `352.68M` | `10.39` | `27.58` | `+8.0` | — | `+15.0` | `-0.004` |
| **D: GDN-D (NoConv, Shared-QK, `shift=1`)** | **`327.21M`** | **`10.35`** (-0.4%) | **`26.40`** | **`+19.6`** | **`+11.68 [+4.56,+19.24]`** | **`+31.5`** | `1.000` |

- **Key single-factor tests**: At 50M (3 seeds), `C → H` cuts 2K PPL across 3/3 seeds by `-6.56%` (`t = +19.09, p = 0.00273`), recovering **82.4%** of the `C → D` NLL gain (at 125M: `-8.66%`, recovering 47.2% of `C → D` NLL). Comparing `D` vs `I` isolates the coupled `ShortConv1d+SiLU` trade-off: `I` lowers 2K PPL (`p = 0.024` at 50M), but reduces 8K `S-only` gain by `-32.5%` at 50M (`t = +8.78, p = 0.0127`) and `-61.1%` at 125M (`DiD +9.86 [+6.17, +13.62]`).

### 4. Decoupled 8K State Interventions (`S-only / k_prev-only / Wrong-S`, `350M`, Two Collections)

![Decoupled 8K State Interventions at 350M](assets/fig3_causal_memory_intervention_350m.png)

Evaluated on identical tail-256 targets (`pos 7936..8191`, strictly `1,792` tokens after the `pos=6144` boundary, `> 2.4x` local RF `745`) across two document collections sharing the frozen 350M checkpoints:

| Constant-State `350M` Model / Comparison | Intervention at `pos=6144` | **Val-40 ΔNLL (`mnat`, 95% CI)** | **Held-out-28 ΔNLL (`mnat`, 95% CI)** |
|---|---|---:|---:|
| **`MindCell` (353M)** | `k_prev`-only reset *(keep `S`)* | `-0.10 [-0.46, +0.25]` | `+0.19 [-0.23, +0.60]` |
| **`GDN-D` (327M)** | `k_prev`-only reset *(keep `S`)* | `-0.06 [-0.46, +0.34]` | `+0.47 [+0.14, +0.80]` |
| **`MindCell` (353M)** | **`S`-only reset** *(keep `k_prev`)* | **`+22.89 [+14.32, +32.45]`** | **`+24.18 [+14.55, +34.99]`** |
| **`GDN-D` (327M)** | **`S`-only reset** *(keep `k_prev`)* | `+11.54 [+5.62, +18.18]` | `+19.63 [+11.20, +29.38]` |
| `Gated DeltaNet (Pure, 353M)` | `S`-only reset | `+5.41 [+1.22, +9.87]` | `+7.96 [+2.84, +13.25]` |
| *DiD (`GDN-D - Pure GDN`)* | *`S`-only difference-in-differences* | *`+6.13 [+2.05, +10.82]` (`t=+2.76`)* | *`+11.68 [+4.56, +19.24]` (`t=+3.08`)* |
| *DiD (`MindCell - Pure GDN`)* | *`S`-only difference-in-differences* | ***`+17.49 [+10.72, +24.78]`** (`t=+4.87`)* | ***`+16.22 [+9.22, +23.96]`** (`t=+4.21`)* |
| *DiD (`MindCell - GDN-D`)* | *`S`-only difference-in-differences* | ***`+11.35 [+6.23, +16.78]`** (`t=+4.15`)* | *`+4.54 [-2.66, +12.56]` (CI spans 0)* |
| **`MindCell` (353M)** | **`Wrong-S` transplant** *(next doc's `S`)* | **`+34.68 [+24.71, +45.90]`** | **`+36.29 [+23.68, +50.53]`** |
| **`GDN-D` (327M)** | **`Wrong-S` transplant** *(next doc's `S`)* | `+24.23 [+17.14, +32.06]` | `+31.52 [+21.50, +42.74]` |
| `Gated DeltaNet (Pure, 353M)` | `Wrong-S` transplant | `+15.12 [+8.79, +22.24]` | `+15.01 [+8.89, +21.47]` |
| *DiD (`GDN-D - Pure GDN`)* | *`Wrong-S` difference-in-differences* | *`+9.10 [+4.40, +14.05]`* | *`+16.50 [+8.42, +25.13]`* |
| *DiD (`MindCell - Pure GDN`)* | *`Wrong-S` difference-in-differences* | ***`+19.56 [+12.80, +26.89]`** (`t=+5.37`)* | ***`+21.28 [+12.88, +30.69]`** (`t=+4.64`)* |
| *DiD (`MindCell - GDN-D`)* | *`Wrong-S` difference-in-differences* | ***`+10.45 [+4.48, +16.57]`*** | *`+4.78 [-5.62, +16.16]` (CI spans 0)* |

On unrepeated 4-digit random passkeys in natural prose (`D in {1024, 2048, 4096}`, `N=48`/distance, teacher-forced per-token argmax), all four constant-state models (`MindCell`, `GDN-D`, `Pure GDN`, `GDN+SWA`) score `0/48 EM` (`MindCell` joint `S+k_prev` reset at `D=1024`: `+0.327 [-0.013, +0.749]` nats).

### 5. Real-Weight Streaming Inference Scaling (`{2K, 8K, 16K, 64K}`, BF16, 5-Trial Median, RTX 4060 8GB)

![350M Real-Weight Streaming Decode Throughput](assets/fig4_context_scaling_1k_64k.png)

All 6 frozen trained 350M checkpoints benchmarked on FineWeb-Edu (`1` warmup + `5` timed trials, `48` decoded tokens, `median [IQR]`). During `64K` prefill, MindCell projects last-token logits once per `2K` chunk (`32` projections) vs once at the end for baselines:

| `350M` Trained Model | Per-Seq Persistent State | Peak VRAM @ `64K` | Decode @ `16K` | Decode @ `64K` | TTFT @ `64K` |
|---|---:|---:|---:|---:|---:|
| **`GDN-D` (Transfer, 327M)** | **`6.09 MiB`** (`6.00` S + `0.09` k) | **`718 MiB`** | **`91.6 [2.0] tok/s`** | **`91.8 [4.5] tok/s`** | **`3.37 [0.03] s`** |
| `Gated DeltaNet (Pure, 353M)` | `6.35 MiB` | `799 MiB` | `66.0 [4.8] tok/s` | `65.6 [0.7] tok/s` | `4.23 [0.44] s` |
| **`MindCell` (Ours, 353M)** | `9.09 MiB` (`3.00` KV + `6.00` S + `0.09` k) | `1,221 MiB` | `47.1 [0.5] tok/s` | `46.8 [1.6] tok/s` | `5.41 [0.01] s` |
| `Gated DeltaNet + SWA` (353M) | `9.35 MiB` | `869 MiB` | `31.9 [1.6] tok/s` | `30.6 [1.8] tok/s` | `5.84 [0.04] s` |
| `nGPT-Llama` (Full Attn, 353M) | `1,536 MiB` @ 16K -> **OOM @ 64K** | OOM | `25.4 [1.9] tok/s` | OOM | OOM |
| `Modern Llama` (Full Attn, 353M) | `1,536 MiB` @ 16K -> **OOM @ 64K** | OOM | `28.5 [1.4] tok/s` | OOM | OOM |

---

## Reproducibility Scope & Quick Start

**What runs completely standalone (all smoke tests and statistical recomputations run without external downloads; pretrained MindCell-350M, GDN-D-350M, and 125M-SFT checkpoints are hosted on [Hugging Face](https://huggingface.co/Tifei/MindCell-350M)):**
1. Full MindCell model architecture + custom Triton kernels (`mindcell/model.py`, `mindcell/triton_wy_ops.py`, `mindcell/triton_sphere_ops.py`), plus the standalone matched-kernel two-sublayer Gated DeltaNet transfer variants (`mindcell/gdn_transfer.py` implementing all five controlled variants `A/C/H/D/I` including exact step-0 `W_k(0):=W_q(0)` initialization for `C` vs `H`). Note that `build_mindcell_v72("350m")` defaults to `(s_init=12.0, s_mul=16.0, sphere_alpha_init=0.06)`; to instantiate the exact paper 350M training configuration from scratch, pass `build_mindcell_v72("350m", s_init=24.0, s_mul=24.0, sphere_alpha_init=0.08)` (`load_mindcell_checkpoint()` restores these automatically from saved `hparams`).
2. Standalone smoke test (`scripts/smoke_repro.py`): checks MindCell and GDN-D parameter counts, exact `C` vs `H` zero-parameter-diff & step-0 initialization parity, future-token masking (`causal_leak < 1e-5`), numerical consistency between full-sequence, chunked-prefill, and single-step decoding (`< 5e-4`), and `1K->16K` constant-state scaling.
3. Raw-array statistical verification (`scripts/reproduce_paper_stats.py` + `results_sanitized/`): recomputes from raw per-document, per-seed, and per-trial arrays (with automated tolerance assertions returning non-zero exit code on mismatch):
   - **Table 1**: 6-model 444-doc & 410-doc held-out CIs (`strict_410_keep_indices.json`) plus Held-out 8K decomposition (including 350M `GDN-D` vs `Pure GDN` / `MindCell`);
   - **Table 3**: 50M 3-seed paired `t`-tests (including Hypersphere->Euclidean) and 125M `shift in {0,1,2}` Val-40 8K surgery;
   - **Table 4 & Appendix Table 10**: 50M × 75M 3-seed five controlled GDN variants (`A/C/H/D/I`, paired `t`-tests for `C->H` and `D vs I`), 125M × 64M five controlled variants (`A/C/H/D/I` + Bootstrap DiDs), 350M × 1.0B `A vs D`, and preliminary 50M × 20M six controlled variants;
   - **Table 5**: 350M decoupled `S-only`/`k_prev-only`/`Wrong-S` CIs and DiDs across `MindCell`, `GDN-D`, and `Pure GDN` (up to `0.01 mnat` export rounding);
   - **Table 6**: 6-model 5-trial median & IQR decode throughput and 64K TTFT.
   Original Val4 PPLs, `lm-eval` scores, and 13-gram corpus counts require raw weights or the 1.09B corpus (not bundled here) and are archived summaries.

*(Language modeling quality was evaluated up to 8K tokens; the 64K benchmark verifies streaming execution stability, memory footprint, and throughput.)*

```bash
git clone https://github.com/DaGouzi007-dst/MindCell.git
cd MindCell
pip install -r requirements.txt

# 1. Standalone smoke test (MindCell + all five controlled GDN variants A/C/H/D/I)
python scripts/smoke_repro.py --tier 50m --skip-train
# Or include a 15-step training smoke check:
python scripts/smoke_repro.py --tier 50m

# 2. Recompute Tables 1 (444/410 & 8K), 3, 4 (plus Appendix Table 10), 5, and 6 from raw bundled arrays with assertions
python scripts/reproduce_paper_stats.py

# 3. Download & verify the frozen MindCell-350M checkpoint (strict=True)
CKPT=$(python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('Tifei/MindCell-350M', 'p23_350m_mindcell_v72_tok1000M_s2026.pt'))")
python scripts/smoke_repro.py --tier 350m --ckpt "$CKPT" --skip-train
```

### Loading the Pretrained `GDN-D-350M` Transfer Checkpoint (`327.2M` params, `6.09 MiB` state, `91.8 tok/s` @ 64K)

```python
import torch
from huggingface_hub import hf_hub_download
from mindcell import build_gdn_transfer

ckpt_path = hf_hub_download("Tifei/MindCell-350M", "p23_350m_gdn_d_shift1_tok1000M_s2026.pt")
ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
sd = {k.replace("_orig_mod.", "", 1): v for k, v in ck["state_dict"].items()}
model = build_gdn_transfer("D", tier="350m", device="cuda")
model.load_state_dict(sd, strict=True)
model.eval()
```

## License

MIT License.
