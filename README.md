# MindCell

[![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-Tifei%2FMindCell--350M-yellow)](https://huggingface.co/Tifei/MindCell-350M) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Unifying Local Attention and Associative Memory in a Single Hyperspherical Residual Block**

![MindCell Architecture Overview](assets/fig0_architecture.png)

MindCell replaces the standard two-sublayer Transformer block (`Attention + SwiGLU FFN`, `O(L)` KV cache, `ShortConv1d`, `SiLU`/`GELU`) with a **single homogeneous residual block on the unit L2 hypersphere**:

1. **No Separate FFN Sublayer & No `ShortConv1d`**: Every layer applies one normalized channel-wise hyperspherical update combining local sliding-window attention (`W = 32`), an `O(1)` read-before-write Householder-like WY-Delta associative state (`S`, tied Q/K with `shift=1` one-step write-key alignment `k_t = q_{t-1}`), and a cubic trilinear mixing core (`u * v * (1 + d_g)`).
2. **No `ReLU` / `GELU` / `SiLU` in the Mixing Core**: Channel mixing uses a pure cubic trilinear product (structural nonlinearities remain in `W=32` local softmax, sigmoid gates, and normalizations).
3. **Custom Hardware-Friendly Triton Kernels**: Five backbone `torch.library.custom_op` operators (`wy_delta_read_first_triton`, `local_window_attn_triton`, `fused_sphere_geodesic_update`, `fused_l2_normalize`, `fused_trilinear_hgb_gate` — linear projections run via cuBLAS GEMMs), a decode kernel (`assoc_step_one_triton`), and autograd-wrapped chunked cosine cross-entropy (`fused_chunked_cosine_ce`).
4. **Constant `O(1)` Per-Sequence Persistent State (`9.09 MiB` at 350M)**: Comprises `3.00 MiB` BF16 `W=32` local KV, `6.00 MiB` FP32 associative matrix `S`, and `0.09 MiB` FP32 previous key `k_prev` (model weights, shared RoPE tables, and temporary buffers accounted separately). Streams to `64K` tokens on an 8GB laptop GPU (`1,221 MiB` peak VRAM).

---

## Summary of Reported Results (`350M x 1.0B` Unique Tokens)

All five `350M` models share the GPT-2 BPE tokenizer (`50,304` padded vocab), identical C2 4-domain training stream (`1,000.08M` unique tokens trained, `T = 2048`, `seed = 2026`), and matched unique parameters (`352.6M–353.1M`, `< 0.14%` spread).

![Per-Scale Validation PPL, Extra-Context Gain, and 350M Held-Out Evaluation](assets/fig1_scaling_and_clean_test.png)

### 1. Held-Out 4-Domain & `8K` Language Modeling (`350M x 1.0B`, RTX 5090)

| Model (`~353M` params) | Architecture Type | Orig Val4 ↓ | **Held-out 4-Dom (444 / 410 strict)** ↓ | Orig `8K` (32 docs) ↓ (`G_ctx`) | **Held-out `8K` (28 docs)** ↓ | Train Speed (5090) |
|---|---|---:|---:|---:|---:|---:|
| **`MindCell` (Ours)** | 1-sublayer, no sep. FFN, `O(1)` | `8.537` | `10.353` / `10.264` | **`22.00`** (`+26.0`) | **`26.645`** *(**#1 of 5**)* | `52,040 tok/s` |
| `Gated DeltaNet (Pure)` | 2-sublayer, `d_ff=2880` SwiGLU, no SWA | `8.494` | `10.390` / `10.284` | `22.72` (`+5.4`) | `27.577` | `48,130 tok/s` |
| `nGPT-Llama` (Local Variant) | 2-sublayer Full Attn + Hypersphere | **`8.326`** | **`10.068`** / **`9.967`** | `28.99` (`Last-2K: 21.60`) | `34.139` (`Last-2K: 26.312`) | `52,106 tok/s` |
| `Modern Llama` (QK-Norm) | 2-sublayer Full Attn + RoPE + SwiGLU | `8.779` | `10.584` / `10.446` | `35.06` (`-429.0`) | `40.919` | **`53,390 tok/s`** |
| `Gated DeltaNet + SWA` (Par.) | 2-sublayer Parallel W=32 SWA + DeltaNet | `8.909` | `10.926` / `10.810` | `24.24` (`+0.2`) | `29.330` | `43,932 tok/s` |

- **Main-Table-Consistent Paired Bootstrap 95% CIs (`rival - MindCell`, `> 0` favors MindCell; token-weighted within domain, equal across 4 domains, 10,000 resamples)**:
  - Held-out 4-Domain (444 docs / 410 strict `stride=1` cross-val & internal deduped subset): vs `Modern Llama` `+22.12 [+16.49, +28.17]` / `+17.62 [+10.48, +26.22] mnat/tok`; vs `GDN+SWA` `+53.93 [+47.98, +59.75]` / `+51.85 [+45.36, +57.58]`; vs `Pure GDN` no significant macro difference (`+3.57 [-1.55, +8.38]` / `+1.96 [-3.69, +6.99]`; on 444 docs MindCell leads FineMath `+23.35 [+14.64, +32.60]` and Code `+25.64 [+9.32, +41.02]`, while on the 410-doc strict subset FineMath remains `+23.68 [+15.00, +33.03]` and Code `N=28` crosses zero at `+18.84 [-0.48, +34.97]`); vs `nGPT` `-27.90 [-33.19, -22.59]` / `-29.33 [-36.64, -21.10]`.
  - Held-out `8K` (28 docs; 0 cross-val and 0 internal `stride=1` 16-gram overlaps): MindCell ranks #1 under full 8K input (`+34.37 [+9.84, +59.78] mnat/tok` vs `Pure GDN`, decomposing into `+17.29` Last-2K baseline + `+17.08 [+9.90, +25.14]` extra-context gain). Against `nGPT` truncated to its `2K` window (`26.312` on Held-out-28; `22.019` on Val-40 vs MindCell-8K `22.411`), paired differences span zero (`-12.59 [-40.70, +14.75]` and `-17.62 [-37.52, +0.18]`).
- **Overlap Screening Disclosure**: Training-test overlap was screened using strided 16-gram matching (`stride=8` short, `stride=16` long) with a low-diversity filter skipping windows with `<8` distinct tokens. Exhaustive `stride=1` verification was available for validation-test and internal test overlap only. Note that the legacy `"zero_overlap_16gram": true` metadata flag inside the bundled held-out evaluation JSON reflects only that initial strided/low-diversity screening; exact `stride=1` cross-validation and internal overlap indices are provided in `results_sanitized/strict_410_keep_indices.json`.
- **Training Throughput Note**: RTX 5090 end-to-end throughput (`+8.1%` vs our Pure GDN baseline) reflects the reported configurations, which differ in micro-batch (`8x16` vs `4x32`), fused chunked cosine CE vs full logits+CE, read-first vs write-first WY, and sequence length (`2048` vs padded `2080`).

### 2. Official EleutherAI `lm-eval` (`v0.4.13`, Zero-Shot 9 Tasks, `350M`)

`Mixed8` uses `acc_norm` on ARC-C, HellaSwag, OpenBookQA and `acc` on the other five tasks; `AllAcc8` uses raw `acc`; `PrefNorm8` uses `acc_norm` whenever defined.

| Model (`350M x 1.0B`) | SciQ | ARC-E | ARC-C* | PIQA | HS | WG* | BoolQ* | OBQA | **Mixed8** | **AllAcc8** | **PrefNorm8** | **LAMBADA ↑** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MindCell` (Ours)** | **74.10** | 48.74 | **25.26** | 60.99 | 29.61 | 52.25 | 60.09 | 31.00 | 47.75% | 45.30% | **46.03%** | 19.00% (260.6) |
| `Gated DeltaNet (Pure)` | 73.10 | 49.03 | 23.89 | **62.19** | **29.98** | 52.09 | 61.28 | **31.60** | **47.90%** | 45.46% | 45.90% | 19.27% (194.0) |
| `nGPT-Llama` (Full Attn) | 73.60 | **49.54** | 24.74 | 61.92 | 29.84 | 51.38 | **62.11** | 29.60 | 47.84% | **45.47%** | 45.61% | **21.99% (183.9)** |
| `Gated DeltaNet + SWA` | 70.70 | 46.84 | 24.83 | 61.15 | 29.78 | **53.20** | 61.35 | 29.40 | 47.16% | 44.69% | 45.26% | 17.87% (254.7) |
| `Modern Llama` (Full Attn) | 73.00 | 46.97 | 22.10 | 61.04 | 29.35 | 51.85 | 61.96 | 27.80 | 46.76% | 44.76% | 44.73% | 20.92% (236.0) |

### 3. Iso-Parameter Ablations & Write-Key Offset Sensitivity (`50M x 32M x 3 Seeds`, Local 3-Domain Val)

![Iso-Parameter Ablations and Write-Key Offset Sensitivity](assets/fig2_causal_ablation_50m.png)

All six configurations remain within `0.1%` of the full model (`51.33M–51.39M`, max-min span `0.104%`, `0.00` causal leak). Shift-0 and shift-2 models were initialized from reconstructed same-seed reference weights (`max|ΔW_0| = 0.00`), while shift-1 uses the paired full-model runs:

| Variant | Local 3-Dom Val PPL (3-Seed) ↓ | Degradation Δ vs Full | Paired t (`df=2`, uncorrected) | Two-Sided p |
|---|---:|---:|---:|---:|
| **`Full MindCell (shift=1)`** | **`33.088 ± 0.234`** | Baseline | — | — |
| `Trilinear -> iso-param SwiGLU (h=788)` | `33.876 ± 0.474` | `+0.789 ± 0.534` *(3/3 directional)* | `+2.56` | `0.125` |
| `Remove W=32 Local Attn (r=912)` | `34.351 ± 0.377` | `+1.263 ± 0.558` *(3/3 directional)* | `+3.92` | `0.059` |
| `Remove Assoc State S (r=784)` | `47.545 ± 0.376` | **`+14.458 ± 0.529`** (`+43.7%`) | **`+47.30`** | **`0.00045`** |
| **`Shift = 0` (`q_t -> v_t`, matched init)** | **`47.803 ± 0.775`** | **`+14.716 ± 0.786`** (`+44.5%`) | **`+32.44`** | **`0.00095`** |
| **`Shift = 2` (`q_{t-2} -> v_t`, matched init)** | **`42.791 ± 1.329`** | **`+9.703 ± 1.154`** (`+29.3%`) | **`+14.56`** | **`0.00468`** |

Among the three tested offsets (`shift in {0, 1, 2}`), `shift=1` is a pronounced minimum across all 3 seeds and all 3 domains.

### 4. Decoupled 8K State Interventions (`S-only / k_prev-only / Wrong-S`, `350M`, Two Collections)

![Decoupled 8K State Interventions at 350M](assets/fig3_causal_memory_intervention_350m.png)

Evaluated on identical tail-256 targets (`pos 7936..8191`, strictly `1,792` tokens after the `pos=6144` boundary, `> 2.4x` local RF `745`) across two document collections sharing the frozen 350M checkpoints:

| Constant-State `350M` Model | Intervention at `pos=6144` | **Val-40 ΔNLL (`mnat`, 95% CI)** | **Held-out-28 ΔNLL (`mnat`, 95% CI)** |
|---|---|---:|---:|
| **`MindCell` (Ours)** | `k_prev`-only reset *(keep `S`)* | `-0.10 [-0.46, +0.25]` *(CI spans 0)* | `+0.19 [-0.23, +0.60]` *(CI spans 0)* |
| **`MindCell` (Ours)** | **`S`-only reset** *(keep `k_prev`)* | **`+22.89 [+14.32, +32.45]`** | **`+24.18 [+14.55, +34.99]`** |
| `Gated DeltaNet (Pure)` | `S`-only reset | `+5.41 [+1.22, +9.87]` | `+7.96 [+2.84, +13.25]` |
| *DiD (`MindCell - Pure GDN`)* | *`S`-only difference-in-differences* | ***`+17.49 [+10.72, +24.78]`** (`t=+4.87`)* | ***`+16.22 [+9.22, +23.96]`** (`t=+4.21`)* |
| **`MindCell` (Ours)** | **`Wrong-S` transplant** *(next doc's `S`)* | **`+34.68 [+24.71, +45.90]`** | **`+36.29 [+23.68, +50.53]`** |
| `Gated DeltaNet (Pure)` | `Wrong-S` transplant | `+15.12 [+8.79, +22.24]` | `+15.01 [+8.89, +21.47]` |
| *DiD (`MindCell - Pure GDN`)* | *`Wrong-S` difference-in-differences* | ***`+19.56 [+12.80, +26.89]`** (`t=+5.37`)* | ***`+21.28 [+12.88, +30.69]`** (`t=+4.64`)* |

Resetting `S` alone recovered ~99% of the mean truncation loss (`22.89/23.14` and `24.18/24.52`); resetting `k_prev` alone produced small estimates whose CIs included zero; transplanting another document's `S` (fixed cyclic next-document pairing) degraded prediction further, indicating document-specific predictive information carried in `S`. On unrepeated 4-digit random passkeys in natural prose (`D in {1024, 2048, 4096}`, `N=48`/distance, teacher-forced per-token argmax), all constant-state models score `0/48 EM` (`MindCell` joint `S+k_prev` reset at `D=1024`: `+0.327 [-0.013, +0.749]` nats).

### 5. Real-Weight Streaming Inference Scaling (`{2K, 8K, 16K, 64K}`, BF16, 5-Trial Median, RTX 4060 8GB)

![350M Real-Weight Streaming Decode Throughput](assets/fig4_context_scaling_1k_64k.png)

All 5 frozen trained 350M checkpoints benchmarked on FineWeb-Edu (`1` warmup + `5` timed trials, `48` decoded tokens, `median [IQR]`). During `64K` prefill, MindCell projects last-token logits once per `2K` chunk (`32` projections) vs once at the end for baselines. Language modeling quality was evaluated up to `8K` tokens; the `64K` benchmark verifies streaming execution stability, memory footprint, and throughput:

| `350M` Trained Model | Per-Seq Persistent State | Peak VRAM @ `64K` | Decode @ `16K` | Decode @ `64K` | TTFT @ `64K` |
|---|---:|---:|---:|---:|---:|
| **`MindCell` (Ours)** | **`9.09 MiB`** (`3.00` KV + `6.00` S + `0.09` k) | `1,221 MiB` | `47.1 [0.5] tok/s` | `46.8 [1.6] tok/s` | `5.41 [0.01] s` |
| `Gated DeltaNet (Pure, no SWA)` | `6.35 MiB` | `799 MiB` | `66.0 [4.8] tok/s` | `65.6 [0.7] tok/s` | `4.23 [0.44] s` |
| `Gated DeltaNet + SWA` (Parallel) | `9.35 MiB` | `869 MiB` | `31.9 [1.6] tok/s` | `30.6 [1.8] tok/s` | `5.84 [0.04] s` |
| `nGPT-Llama` (Full Attn) | `1,536 MiB` @ 16K -> **OOM @ 64K** | OOM | `25.4 [1.9] tok/s` | OOM | OOM |
| `Modern Llama` (Full Attn) | `1,536 MiB` @ 16K -> **OOM @ 64K** | OOM | `28.5 [1.4] tok/s` | OOM | OOM |

---

## Reproducibility Scope & Quick Start

**What runs completely standalone (all standalone tests and stats recomputation run without external downloads; pretrained checkpoints are on [Hugging Face](https://huggingface.co/Tifei/MindCell-350M)):**
1. Full MindCell model architecture + custom Triton kernels (`mindcell/`). Note that `build_mindcell_v72("350m")` defaults to `(s_init=12.0, s_mul=16.0, sphere_alpha_init=0.06)`; to instantiate the exact paper 350M training configuration from scratch, pass `build_mindcell_v72("350m", s_init=24.0, s_mul=24.0, sphere_alpha_init=0.08)` (`load_mindcell_checkpoint()` restores these automatically from saved `hparams`).
2. Standalone smoke test (`scripts/smoke_repro.py`): checks parameter counts, future-token masking (`causal_leak < 1e-5`), numerical consistency between full-sequence, chunked-prefill, and single-step decoding (`< 5e-4`), and `1K->16K` constant-state scaling.
3. Raw-array statistical verification (`scripts/reproduce_paper_stats.py` + `results_sanitized/`): recomputes from raw per-document, per-seed, and per-trial arrays (with automated tolerance assertions returning non-zero exit code on mismatch) Table 1 (444-doc & 410-doc held-out CIs via `strict_410_keep_indices.json`, plus Held-out 8K decomposition), Table 3 (50M 3-seed paired `t`-tests), Table 4 (350M decoupled `S-only`/`k_prev-only`/`Wrong-S` CIs and DiDs; up to `0.01 mnat` export rounding), and Table 5 (5-trial median & IQR decode throughput and 64K TTFT). Original Val4 PPLs, `lm-eval` scores, and 13-gram corpus counts require raw weights or the 1.09B corpus (not bundled here) and are archived summaries.

```bash
git clone https://github.com/DaGouzi007-dst/MindCell.git
cd MindCell
pip install -r requirements.txt huggingface_hub

# 1. Standalone smoke test (future-token masking, chunk/step consistency, O(1) cache)
python scripts/smoke_repro.py --tier 50m

# 2. Recompute Tables 1 (444/410 & 8K), 3, 4, and 5 from raw bundled arrays with assertions
python scripts/reproduce_paper_stats.py

# 3. Download & verify the frozen 350M checkpoint (strict=True)
CKPT=$(python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('Tifei/MindCell-350M', 'p23_350m_mindcell_v72_tok1000M_s2026.pt'))")
python scripts/smoke_repro.py --tier 350m --ckpt "$CKPT" --skip-train
```

## License

MIT License.
