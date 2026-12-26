# MindCell

**Unifying Local Attention and Associative Memory in a Single Hyperspherical Residual Block**

> **Pretrained Checkpoints (350M Base & 125M Chat-SFT)**: [huggingface.co/Tifei/MindCell-350M](https://huggingface.co/Tifei/MindCell-350M)

MindCell replaces the standard two-sublayer Transformer block (`Attention + SwiGLU FFN`, `O(L)` KV cache, `ShortConv1d`, `SiLU`/`GELU`) with a **single homogeneous residual block on the unit L2 hypersphere**:

1. **No Separate FFN Sublayer & No `ShortConv1d`**: Every layer applies one normalized channel-wise hyperspherical residual update combining local sliding-window attention (`W = 32`), an `O(1)` read-before-write Householder WY-Delta associative state (`S`, tied Q/K with `shift=1` transition binding), and a trilinear mixing core (`u * v * (1 + d_g)`).
2. **No `ReLU` / `GELU` / `SiLU` in the Mixing Core**: Channel mixing uses a pure cubic trilinear product (no elementwise activation functions in the mixing core; nonlinearities are strictly structural: `W=32` local softmax, scalar write/decay gates, content-and-readout-energy joint gating, and unit-sphere L2 normalization).
3. **Custom Hardware-Friendly Triton Kernels**: Chunkwise WY-Delta recurrence (`wy_delta_read_first_triton`), fused `O(T·W)` local window attention, fused normalized channel-wise hyperspherical update, fused trilinear elementwise product (linear projections via GEMM), and Liger-style chunked cosine cross-entropy (5 backbone `torch.library.custom_op`s + autograd-wrapped chunked CE).
4. **Constant `O(1)` Per-Sequence Persistent State (`9.09 MiB` at 350M)**: Streams cleanly to `64K` tokens on a single consumer laptop GPU (`RTX 4060 8GB`, `1,221 MB` peak VRAM; model weights, shared RoPE tables, and workspace accounted separately) and exhibits **3×–4× larger surgical `S`-only causal long-context memory utilization** than matched-kernel pure `Gated DeltaNet`.

---

## Core Empirical Results (Iso-Parameter `350M × 1.0B` Unique Tokens)

All five `350M` models share the exact same GPT-2 BPE tokenizer (`50,304` padded vocab), identical 4-domain training stream (`FineWeb-Edu + Cosmopedia + FineMath + Python Code`, `1,000.08M` unique tokens trained, `T = 2048`, `seed = 2026`), and matched unique parameter count (`352.6M–353.1M`, `< 0.14%` spread).

![Scaling, Extra-Context Gain, and Independent Test Verification](assets/fig1_scaling_and_clean_test.png)

### 1. Pretraining, Disjoint-Shard Independent Test Set & `8K` Extrapolation (`350M × 1.0B`, Single RTX 5090)

| Model (`~353M` params) | Architecture Type | Val4 PPL ↓ | **Indep. 4-Dom (444 / 410 strict)** ↓ | Val `8K` PPL ↓ (`G_ctx`) | **Indep. `8K` (28 docs, 0 overlap)** ↓ | Train Speed (5090) |
|---|---|---:|---:|---:|---:|---:|
| **`MindCell` (Ours)** | 1-sublayer, no sep. FFN, `O(1)` | `8.537` | **`10.353`** / **`10.264`** | **`22.00`** (**`+26.0`**) | **`26.645`** *(**#1 of 5**)* | **`52,040 tok/s`** |
| `Gated DeltaNet (Pure, Matched-Kernel)` | 2-sublayer, `d_ff=2880` SwiGLU, no SWA | `8.494` | `10.390` / `10.284` | `22.72` (`+5.4`) | `27.577` | `48,130 tok/s` |
| `nGPT-Llama` (Local Variant) | 2-sublayer Full Attn + Hypersphere + SwiGLU | **`8.326`** | **`10.068`** / **`9.967`** | `28.99` (`2K: 21.60`) | `34.139` (`2K: 26.312`) | `52,106 tok/s` |
| `Modern Llama` (QK-Norm) | 2-sublayer Full Attn + RoPE + SwiGLU | `8.779` | `10.584` / `10.446` | `35.06` (`-429.0`) | `40.919` | `53,390 tok/s` |
| `Gated DeltaNet + SWA` (Parallel) | 2-sublayer Parallel W=32 SWA + DeltaNet + SwiGLU | `8.909` | `10.926` / `10.810` | `24.24` (`+0.2`) | `29.330` | `43,932 tok/s` |

- **Main-Table-Consistent Paired Bootstrap 95% CIs (`rival − MindCell`, `> 0` = MindCell better; token-weighted within domain, equal across 4 domains, 10,000 resamples)**:
  - Indep. 4-Domain (444 docs / 410 strict `stride=1` deduped sensitivity subset): vs `Modern Llama` **`+22.12 [+16.49, +28.17]`** / **`+17.62 [+10.48, +26.22] mnat/tok`**; vs `GDN+SWA` **`+53.93 [+47.98, +59.75]`** / **`+51.85 [+45.36, +57.58]`**; vs `Pure GDN` statistical parity (`+3.57 [-1.55, +8.38]` / `+1.96 [-3.69, +6.99]`); vs `nGPT` `-27.90 [-33.19, -22.59]` / `-29.33 [-36.64, -21.10]`.
  - Indep. `8K` Long Docs (28 docs, strictly 0 cross-val and 0 internal `stride=1` 16-gram overlaps): MindCell ranks **#1 of all 5 models** under full 8K input, significantly beating `Pure GDN` by **`+34.37 [+9.84, +59.78] mnat/tok`** (`71.4%` win), `GDN+SWA` by `+96.00`, `nGPT` by `+247.82`, and `Llama` by `+428.98`. Against `nGPT` truncated to its `2K` training window (`26.312` on Clean-28; `21.602` on Val-40), differences are not statistically significant (`-12.59 [-40.70, +14.75]` on Clean-28; `-17.62 [-37.52, +0.18]` on Val-40).
- **Baseline Implementation Disclosure**: `Gated DeltaNet (Pure, Matched-Kernel)` shares the same Triton WY-Delta kernel with `α = σ(x), β = 2σ(y)` (differing in decay parameterization from upstream FLA defaults); `nGPT-Llama` is a local hyperspherical Llama variant trained with standard AdamW without per-step weight-matrix renormalization projection.

### 2. Official EleutherAI `lm-evaluation-harness` (`v0.4.13`, Zero-Shot 9 Tasks, `350M`)

All three aggregation rules are reported transparently (`Mixed8`: harness default; `AllAcc8`: raw `acc`; `PrefNorm8`: `acc_norm` whenever defined):

| Model (`350M × 1.0B`) | SciQ | ARC-E | ARC-C* | PIQA | HS | WG* | BoolQ* | OBQA | **Mixed8** | **AllAcc8** | **PrefNorm8** | **LAMBADA ↑** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MindCell` (Ours)** | **74.10** | 48.74 | **25.26** | 60.99 | 29.61 | 52.25 | 60.09 | 31.00 | 47.75% | 45.30% | **46.03%** | 19.00% (260.6) |
| `Gated DeltaNet (Pure)` | 73.10 | 49.03 | 23.89 | **62.19** | **29.98** | 52.09 | 61.28 | **31.60** | **47.90%** | 45.46% | 45.90% | 19.27% (194.0) |
| `nGPT-Llama` (Full Attn) | 73.60 | **49.54** | 24.74 | 61.92 | 29.84 | 51.38 | **62.11** | 29.60 | 47.84% | **45.47%** | 45.61% | **21.99% (183.9)** |
| `Gated DeltaNet + SWA` | 70.70 | 46.84 | 24.83 | 61.15 | 29.78 | **53.20** | 61.35 | 29.40 | 47.16% | 44.69% | 45.26% | 17.87% (254.7) |
| `Modern Llama` (Full Attn) | 73.00 | 46.97 | 22.10 | 61.04 | 29.35 | 51.85 | 61.96 | 27.80 | 46.76% | 44.76% | 44.73% | 20.92% (236.0) |

> \* `ARC-C`, `WinoGrande`, and `BoolQ` lie near chance/majority baselines (`±0.9%–1.4%` SE). Under all three aggregation rules, `MindCell`, `Gated DeltaNet (Pure)`, and `nGPT-Llama` are statistically comparable (`≤ 0.42 pp` spread) and consistently outperform `Modern Llama` and parallel `GDN+SWA`.

### 3. Iso-Parameter Causal Ablation & Bit-Identical-Init `Shift=0/1/2` V-Shaped Valley (`50M × 32M × 3 Seeds`)

![Causal Architecture Ablation and One-Step Transition Resonance Valley](assets/fig2_causal_ablation_50m.png)

All variants match parameters within `0.093%` (`51.33M–51.39M`) with verified `0.00e+00` causal leak on paired block-shuffled streams (`seeds ∈ {2026, 2027, 2028}`, `lr=2.5e-3`). The `Shift=0` and `Shift=2` controls copy **bit-identical step-0 weights (`max|ΔW₀| = 0.00e+00`)** from `Full MindCell (shift=1)`:

| Variant | ValMacro PPL (3-Seed) ↓ | Degradation Δ vs Full | Paired t (`df=2`) | Two-Sided p |
|---|---:|---:|---:|---:|
| **`Full MindCell (shift=1)`** | **`33.088 ± 0.234`** | Baseline | — | — |
| `HGB → iso-param SwiGLU (h=788)` | `33.876 ± 0.474` | `+0.789 ± 0.534` *(3/3 directional)* | `+2.56` | `0.125` |
| `Remove W=32 Local Attn (HGB r=912)` | `34.351 ± 0.377` | `+1.263 ± 0.558` *(3/3 directional)* | `+3.92` | `0.059` |
| `Remove Assoc State S (HGB r=784)` | `47.545 ± 0.376` | **`+14.458 ± 0.529`** (`+43.7%`) | **`+47.30`** | **`0.00045`** |
| **`Shift = 0` (`q_t → v_t`, bit-identical init)** | **`47.803 ± 0.775`** | **`+14.716 ± 0.786`** (`+44.5%`) | **`+32.44`** | **`0.00095`** |
| **`Shift = 2` (`q_{t-2} → v_t`, bit-identical init)** | **`42.791 ± 1.329`** | **`+9.703 ± 1.154`** (`+29.3%`) | **`+14.56`** | **`0.00468`** |

A sharp **V-shaped resonance valley (`47.80 ↘ 33.09 ↗ 42.79`)** holds on 3/3 seeds with bit-identical initialization, demonstrating that one-step transition binding (`q_{t-1} → v_t`) is uniquely optimal for tied-QK read-before-write autoregressive prediction.

### 4. Surgical Fixed-State Decoupling (`S-only / k_prev-only / Wrong-S`, `350M`, Double-Replicated)

![Surgical Fixed-State Causal Memory Decoupling and Verbatim Passkey Boundary](assets/fig3_causal_memory_intervention_350m.png)

Evaluating identical tail-256 targets (`pos 7936..8191`, strictly `1,792` tokens after the `6144` boundary — `> 2.4×` the 24-layer `W=32` theoretical receptive field `745`):

| Constant-State `350M` Model | Surgical Intervention at `pos=6144` | **Val-40 ΔNLL (`mnat`, 95% CI)** | **Clean-28 ΔNLL (`mnat`, 95% CI)** |
|---|---|---:|---:|
| **`MindCell` (Ours)** | `k_prev`-only reset *(leave `S` intact)* | `-0.10 [-0.46, +0.25]` *(exact zero)* | `+0.19 [-0.23, +0.60]` *(exact zero)* |
| **`MindCell` (Ours)** | **`S`-only reset** *(leave `k_prev` intact)* | **`+22.89 [+14.32, +32.45]`** | **`+24.18 [+14.55, +34.99]`** |
| `Gated DeltaNet (Pure)` | `S`-only reset | `+5.41 [+1.22, +9.87]` | `+7.96 [+2.84, +13.25]` |
| *DiD (`MindCell − Pure GDN`)* | *`S`-only paired difference-in-differences* | ***`+17.49 [+10.72, +24.78]`** (`t=+4.87`)* | ***`+16.22 [+9.22, +23.96]`** (`t=+4.21`)* |
| **`MindCell` (Ours)** | **`Wrong-S` transplant** *(other doc's `S`)* | **`+34.68 [+24.71, +45.90]`** | **`+36.29 [+23.68, +50.53]`** |
| `Gated DeltaNet (Pure)` | `Wrong-S` transplant | `+15.12 [+9.31, +21.38]` | `+15.01 [+8.25, +22.41]` |
| *DiD (`MindCell − Pure GDN`)* | *`Wrong-S` paired difference-in-differences* | ***`+19.56 [+12.80, +26.89]`** (`t=+5.37`)* | ***`+21.28 [+12.88, +30.69]`** (`t=+4.64`)* |

Resetting `k_prev` alone has **zero causal effect** (`~0.0 mnat`), isolating 100% of the long-range gain to the associative matrix `S`. Across both independent 8K sets, `MindCell` shows **3×–4× larger `S`-only memory utilization** and **`+19.6 / +21.3 mnat` larger wrong-state disruption** than `Pure GDN`.

### 5. Real-Weight Streaming Inference Scaling (`2K → 64K`, BF16, 5-Trial Median, RTX 4060 8GB)

![350M Real-Weight Streaming Inference Scaling](assets/fig4_context_scaling_1k_64k.png)

All 5 **frozen trained** 350M checkpoints benchmarked on real FineWeb-Edu text with unified last-token-only prefill logits (`chunk = 2048`, 1 warmup + 5 timed trials, reporting `median [IQR]`):

| `350M` Trained Model | Per-Seq Persistent State | Peak VRAM @ `64K` | Decode @ `16K` | Decode @ `64K` | TTFT @ `64K` |
|---|---:|---:|---:|---:|---:|
| **`MindCell` (Ours)** | **`9.09 MiB`** (constant `2K→64K`) | `1,221 MB` | `47.1 [0.5] tok/s` | `46.8 [1.6] tok/s` | `5.41 [0.01] s` |
| `Gated DeltaNet (Pure, no SWA)` | `6.35 MiB` (constant) | `799 MB` | `66.0 [4.8] tok/s` | `65.6 [0.7] tok/s` | `4.23 [0.44] s` |
| `Gated DeltaNet + SWA` (Parallel) | `9.35 MiB` (constant) | `869 MB` | `31.9 [1.6] tok/s` | `30.6 [1.8] tok/s` | `5.84 [0.04] s` |
| `nGPT-Llama` (Full Attn) | `1,536 MiB` @ 16K → **OOM @ 64K** | OOM | `25.4 [1.9] tok/s` | OOM | OOM |
| `Modern Llama` (Full Attn) | `1,536 MiB` @ 16K → **OOM @ 64K** | OOM | `28.5 [1.4] tok/s` | OOM | OOM |

---

## Contamination Audit & Honest Limitations

- **Deduplication & 13-Gram Contamination Disclosure**: Training preprocessing used normalized 512-char BLAKE2b prefix deduplication. Scanning the exact `1,000.08M` trained prefix (and full `1,089.93M` bin) across all 10 official evaluation suites yields 13-gram overlap: `OpenBookQA 0.000%`, `ARC-C 0.000%`, `WinoGrande 0.000%`, `PIQA 0.218%`, `HellaSwag 0.309%`, `ARC-E 0.379%`, `LAMBADA 0.563%`, `SciQ(Q+A) 0.900%`. Wikipedia-passage tasks show expected educational-corpus overlap (`SciQ+support: 9.200%`, `BoolQ: 10.428%`), identically shared across all five models. Because the 444-doc independent short test set used strided (`stride=8`) 16-gram filtering against the training corpus, an exact `stride=1` check against the original val set and internal docs identified 34 overlapping short docs; removing all 34 (leaving 410 docs) preserves all conclusions (`+17.62 mnat` vs Llama, `+1.96 [-3.69, +6.99]` tie vs Pure GDN). The 28 independent 8K long documents have **0** cross-val and **0** internal `stride=1` overlaps.
- **Verbatim Random-Key Negative Result**: On arbitrary unrepeated 4-digit passkeys buried in natural Cosmopedia prose at `D ∈ {1024, 2048, 4096}` (strictly `> 745` local RF), **all constant-state models** (`MindCell`, `Pure GDN`, `GDN+SWA`) achieve **`0/48 (0.0%)` exact match** (`MindCell` `S`-reset at `D=1024` gives `+0.327 [-0.013, +0.749]` nats, crossing zero), whereas full-KV `nGPT` achieves `10.4%` EM / `68.8%` 2-way flip at `D=1024` before collapsing to `0.0%` at `D ≥ 2048`.
- **Honest Trade-Offs vs Pure Gated DeltaNet & nGPT-Llama**: On short contexts (`≤ 2K`), `MindCell` ties `Pure GDN` statistically rather than outperforming it, and trails full-attention `nGPT-Llama` (`10.35` vs `10.07`; `LAMBADA 19.00%` vs `21.99%`). In eager single-token decode, `Pure GDN` is faster (`65.6` vs `46.8 tok/s`) with smaller per-sequence state (`6.35` vs `9.09 MiB`). MindCell's extra `2.74 MiB` trades single-token eager decode overhead for a single-sublayer FFN-free architecture, `+8.1%` faster 5090 training throughput, and **3×–4× stronger surgical fixed-state 8K memory utilization**.

---

## Quick Start & Reproduction

```bash
# 1. Clone repository & install dependencies
git clone https://github.com/DaGouzi007-dst/MindCell.git
cd MindCell
pip install -r requirements.txt huggingface_hub

# 2. Standalone self-test (causal zero-leak, chunk/step parity, 1K->16K O(1) state, training smoke)
python scripts/smoke_repro.py --tier 50m

# 3. Auto-download the pretrained 350M checkpoint from Hugging Face & verify (strict=True)
CKPT=$(python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('Tifei/MindCell-350M', 'p23_350m_mindcell_v72_tok1000M_s2026.pt'))")
python scripts/smoke_repro.py --tier 350m --ckpt "$CKPT" --skip-train
```

## License

MIT License.
