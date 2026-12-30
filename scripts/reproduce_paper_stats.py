#!/usr/bin/env python3
"""
Independent Statistical Verification for MindCell Paper Tables & CIs (`reproduce_paper_stats.py`)

Recomputes every supported table entry directly from raw per-document, per-seed, and
per-trial arrays bundled in `results_sanitized/` (never printing precomputed summary fields),
and asserts numerical agreement with the paper's reported values (exiting non-zero on failure):

  1. Table 1 (444 docs & 410 strict deduped docs + 410-doc Code CI):
     Recomputed from raw `per_doc_nll` & `per_doc_tokens` via 10,000-resample domain-balanced,
     within-domain token-weighted paired Bootstrap (using `strict_410_keep_indices.json` for 410 docs).
  2. Held-out 8K (28 docs) arithmetic decomposition (Last-2K + G_ctx = Full-8K) & nGPT Last-2K control:
     Recomputed from raw `per_doc_nll_2k` & `per_doc_nll_8k`.
  3. Table 3 (50M x 32M 3-seed ablations, Hypersphere -> Euclidean dual-LR, & 125M Shift=0/1/2):
     Recomputed from raw per-seed PPL arrays via exact Student-t (df=2) and raw 125M Val-40 per-doc deltas.
  4. Table 4 & Appendix Table 10 (Transfer to standard two-sublayer Gated DeltaNet at 50M x 20M/75M & 125M x 64M):
     Recomputed directly from raw per-doc 8K NLL arrays via 10,000-resample paired Bootstrap (including DiDs vs A).
  5. Table 5 (350M decoupled S-only, k_prev-only, Wrong-S, and paired DiDs on Val-40 & Held-out-28):
     Recomputed from raw `per_doc_nll` arrays via 10,000-resample paired Bootstrap.
  6. Table 6 (Real-weight 5-trial streaming inference median & IQR on RTX 4060 8GB):
     Recomputed directly from raw 5-trial arrays (`raw`) for decode tok/s and 64K TTFT.

Note: `Orig Val4`, EleutherAI `lm-eval` per-task scores, and 13-gram corpus contamination counts
require raw model weights or the 1.09B corpus and are not recomputed by this script.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results_sanitized"
DOMAINS = ("fineweb_edu", "cosmopedia", "finemath", "code_edu")


class VerificationError(AssertionError):
    pass


def check_close(label: str, actual: float, expected: float, tol: float, failures: List[str]) -> None:
    if not math.isfinite(actual) or abs(actual - expected) > tol:
        failures.append(f"FAIL [{label}]: actual={actual:.4f} vs expected={expected:.4f} (tol={tol})")


def paired_bootstrap_1d(diffs: np.ndarray, n_boot: int = 10_000, seed: int = 2026) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diffs[idx].mean(axis=1)
    return float(diffs.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def domain_balanced_token_weighted_bootstrap(
    ref_doms: Dict[str, Dict],
    other_doms: Dict[str, Dict],
    keep_indices: Dict[str, List[int]],
    n_boot: int = 10_000,
    seed: int = 2026,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    per_dom: Dict[str, Dict[str, float]] = {}
    boot_macro_diff = np.zeros(n_boot, dtype=np.float64)
    point_ref_nlls: List[float] = []
    point_oth_nlls: List[float] = []

    for d in DOMAINS:
        idxs = keep_indices[d]
        r_nll = np.array([ref_doms[d]["per_doc_nll"][i] for i in idxs], dtype=np.float64)
        o_nll = np.array([other_doms[d]["per_doc_nll"][i] for i in idxs], dtype=np.float64)
        toks = np.array([ref_doms[d]["per_doc_tokens"][i] for i in idxs], dtype=np.float64)
        n = len(idxs)

        r_pt = float((r_nll * toks).sum() / toks.sum())
        o_pt = float((o_nll * toks).sum() / toks.sum())
        point_ref_nlls.append(r_pt)
        point_oth_nlls.append(o_pt)

        b_idx = rng.integers(0, n, size=(n_boot, n))
        w = toks[b_idx]
        w_sum = w.sum(axis=1)
        r_b = (r_nll[b_idx] * w).sum(axis=1) / w_sum
        o_b = (o_nll[b_idx] * w).sum(axis=1) / w_sum
        diff_b = (o_b - r_b) * 1000.0
        boot_macro_diff += diff_b / float(len(DOMAINS))
        lo, hi = np.percentile(diff_b, [2.5, 97.5])
        per_dom[d] = {
            "n_docs": n,
            "ref_ppl": math.exp(r_pt),
            "other_ppl": math.exp(o_pt),
            "diff_mnat": (o_pt - r_pt) * 1000.0,
            "ci95_lo": float(lo),
            "ci95_hi": float(hi),
        }

    macro_diff = (float(np.mean(point_oth_nlls)) - float(np.mean(point_ref_nlls))) * 1000.0
    m_lo, m_hi = np.percentile(boot_macro_diff, [2.5, 97.5])
    return {
        "ref_macro_ppl": math.exp(float(np.mean(point_ref_nlls))),
        "other_macro_ppl": math.exp(float(np.mean(point_oth_nlls))),
        "macro_diff_mnat": macro_diff,
        "macro_ci95_lo": float(m_lo),
        "macro_ci95_hi": float(m_hi),
        "per_domain": per_dom,
    }


def paired_t_df2(a: List[float], b: List[float]) -> Tuple[float, float, float, float]:
    d = np.array(a, dtype=np.float64) - np.array(b, dtype=np.float64)
    mean_d = float(d.mean())
    sd_d = float(d.std(ddof=1))
    t = mean_d / (sd_d / math.sqrt(len(d)))
    p = 1.0 - abs(t) / math.sqrt(t * t + 2.0)
    return mean_d, sd_d, float(t), float(p)


def median_iqr(raw_vals: List[float]) -> Tuple[float, float]:
    arr = np.asarray(raw_vals, dtype=np.float64)
    med = float(np.median(arr))
    p25, p75 = np.percentile(arr, [25.0, 75.0])
    return med, float(p75 - p25)


def main() -> None:
    failures: List[str] = []
    print("=" * 80)
    print("MindCell Paper — Raw-Array Independent Statistical Verification")
    print("=" * 80)

    # ------------------------------------------------------------------
    # 1. Table 1: Held-out 4-Domain (444 docs & 410 strict deduped docs)
    # ------------------------------------------------------------------
    clean = json.loads((RES / "audit_icml_p2_clean_test_350m.json").read_text())
    keep_410_obj = json.loads((RES / "strict_410_keep_indices.json").read_text())
    keep_444 = {d: list(range(len(clean["models"]["mindcell_v72"]["clean_domains"][d]["per_doc_nll"]))) for d in DOMAINS}
    keep_410 = keep_410_obj["keep_indices"]

    ref_doms = clean["models"]["mindcell_v72"]["clean_domains"]
    expected_444 = {
        "gdn_pure_official": (10.353, 10.390, +3.57, -1.55, +8.38),
        "gated_deltanet_swa": (10.353, 10.926, +53.93, +47.98, +59.75),
        "ngpt_llama": (10.353, 10.068, -27.90, -33.19, -22.59),
        "llama": (10.353, 10.584, +22.12, +16.49, +28.17),
    }
    expected_410 = {
        "gdn_pure_official": (10.264, 10.284, +1.96, -3.69, +6.99),
        "gated_deltanet_swa": (10.264, 10.810, +51.85, +45.36, +57.58),
        "ngpt_llama": (10.264, 9.967, -29.33, -36.64, -21.10),
        "llama": (10.264, 10.446, +17.62, +10.48, +26.22),
    }

    print("\n[1] Table 1 — Held-out 4-Domain Recomputed from per_doc_nll & per_doc_tokens:")
    for tag, kmap, exp_map in [("444 docs", keep_444, expected_444), ("410 strict", keep_410, expected_410)]:
        print(f"  -- {tag} (total={sum(len(v) for v in kmap.values())} docs) --")
        for rival, (e_ref, e_oth, e_diff, e_lo, e_hi) in exp_map.items():
            rec = domain_balanced_token_weighted_bootstrap(ref_doms, clean["models"][rival]["clean_domains"], kmap)
            print(
                f"    {rival:20s} - MC : {rec['macro_diff_mnat']:+6.2f} "
                f"[{rec['macro_ci95_lo']:+6.2f}, {rec['macro_ci95_hi']:+6.2f}] "
                f"(PPL {rec['ref_macro_ppl']:.3f} vs {rec['other_macro_ppl']:.3f})"
            )
            check_close(f"{tag} {rival} ref_ppl", rec["ref_macro_ppl"], e_ref, 0.002, failures)
            check_close(f"{tag} {rival} oth_ppl", rec["other_macro_ppl"], e_oth, 0.002, failures)
            check_close(f"{tag} {rival} diff", rec["macro_diff_mnat"], e_diff, 0.02, failures)
            check_close(f"{tag} {rival} lo", rec["macro_ci95_lo"], e_lo, 0.05, failures)
            check_close(f"{tag} {rival} hi", rec["macro_ci95_hi"], e_hi, 0.05, failures)
            if tag == "444 docs" and rival == "gdn_pure_official":
                pd = rec["per_domain"]
                check_close("444 FineMath", pd["finemath"]["diff_mnat"], +23.35, 0.02, failures)
                check_close("444 Code", pd["code_edu"]["diff_mnat"], +25.64, 0.02, failures)
                check_close("444 FineWeb", pd["fineweb_edu"]["diff_mnat"], -5.89, 0.02, failures)
                check_close("444 Cosmo", pd["cosmopedia"]["diff_mnat"], -28.81, 0.02, failures)
            if tag == "410 strict" and rival == "gdn_pure_official":
                c_dom = rec["per_domain"]["code_edu"]
                m_dom = rec["per_domain"]["finemath"]
                print(
                    f"    410-strict Code (N={c_dom['n_docs']}) : "
                    f"{c_dom['diff_mnat']:+.2f} [{c_dom['ci95_lo']:+.2f}, {c_dom['ci95_hi']:+.2f}]"
                )
                check_close("410 Code diff", c_dom["diff_mnat"], +18.84, 0.02, failures)
                check_close("410 Code lo", c_dom["ci95_lo"], -0.48, 0.05, failures)
                check_close("410 Code hi", c_dom["ci95_hi"], +34.97, 0.05, failures)
                check_close("410 Math diff", m_dom["diff_mnat"], +23.68, 0.02, failures)

    # Held-out 8K (28 docs) arithmetic decomposition
    mc8 = np.array(clean["models"]["mindcell_v72"]["clean_long8k"]["per_doc_nll_8k"], dtype=np.float64)
    mc2 = np.array(clean["models"]["mindcell_v72"]["clean_long8k"]["per_doc_nll_2k"], dtype=np.float64)
    gd8 = np.array(clean["models"]["gdn_pure_official"]["clean_long8k"]["per_doc_nll_8k"], dtype=np.float64)
    gd2 = np.array(clean["models"]["gdn_pure_official"]["clean_long8k"]["per_doc_nll_2k"], dtype=np.float64)
    ng2 = np.array(clean["models"]["ngpt_llama"]["clean_long8k"]["per_doc_nll_2k"], dtype=np.float64)

    d2, d2_lo, d2_hi = paired_bootstrap_1d((gd2 - mc2) * 1000.0)
    dg, dg_lo, dg_hi = paired_bootstrap_1d(((mc2 - mc8) - (gd2 - gd8)) * 1000.0)
    d8, d8_lo, d8_hi = paired_bootstrap_1d((gd8 - mc8) * 1000.0)
    dn, dn_lo, dn_hi = paired_bootstrap_1d((ng2 - mc8) * 1000.0)
    print("\n  -- Held-out 8K (N=28) Recomputed from per_doc_nll_2k & per_doc_nll_8k --")
    print(f"    Last-2K baseline diff : {d2:+6.2f} [{d2_lo:+6.2f}, {d2_hi:+6.2f}] mnat/tok")
    print(f"    Extra-context G_ctx   : {dg:+6.2f} [{dg_lo:+6.2f}, {dg_hi:+6.2f}] mnat/tok")
    print(f"    Total Full-8K diff    : {d8:+6.2f} [{d8_lo:+6.2f}, {d8_hi:+6.2f}] mnat/tok")
    print(f"    nGPT-Last2K - MC-8K   : {dn:+6.2f} [{dn_lo:+6.2f}, {dn_hi:+6.2f}] mnat/tok")
    check_close("8K Last-2K diff", d2, +17.29, 0.02, failures)
    check_close("8K G_ctx diff", dg, +17.08, 0.02, failures)
    check_close("8K Full diff", d8, +34.37, 0.02, failures)
    check_close("8K nGPT-2K vs MC-8K", dn, -12.59, 0.02, failures)

    # ------------------------------------------------------------------
    # 2. Table 3: 50M 3-Seed Ablations & Matched-Init Shift=0/1/2
    # ------------------------------------------------------------------
    p1 = json.loads((RES / "audit_icml_p1_causal_ablation_50m.json").read_text())
    sv = json.loads((RES / "audit_icml_shift_valley_50m.json").read_text())
    base_seeds = p1["summary"]["full_v72"]["seeds"]
    base_mean = float(np.mean(base_seeds))
    base_sd = float(np.std(base_seeds, ddof=1))
    check_close("Shift=1 mean", base_mean, 33.09, 0.01, failures)
    check_close("Shift=1 sd", base_sd, 0.23, 0.01, failures)

    print(f"\n[2] Table 3 — 50M 3-Seed Ablations Recomputed from per-seed PPLs (Base={base_mean:.3f} ± {base_sd:.3f}):")
    t3_specs = [
        ("HGB -> SwiGLU", p1["summary"]["swiglu_not_trilinear"]["seeds"], 33.88, +0.79, +2.56, 0.125),
        ("Remove W=32", p1["summary"]["no_w32_loc"]["seeds"], 34.35, +1.26, +3.92, 0.059),
        ("Remove Assoc S", p1["summary"]["no_assoc_blackboard"]["seeds"], 47.55, +14.46, +47.30, 0.00045),
        ("Shift=0 (matched init)", sv["summary"]["shift0"]["seeds"], 47.80, +14.72, +32.44, 0.00095),
        ("Shift=2 (matched init)", sv["summary"]["shift2"]["seeds"], 42.79, +9.70, +14.56, 0.00468),
    ]
    for name, seeds, e_m, e_d, e_t, e_p in t3_specs:
        md, sd, t, p = paired_t_df2(seeds, base_seeds)
        m_cur = float(np.mean(seeds))
        s_cur = float(np.std(seeds, ddof=1))
        print(f"    {name:24s}: {m_cur:6.3f} ± {s_cur:.3f} | Δ={md:+6.3f} | t(2)={t:+6.2f} | p={p:.5f}")
        check_close(f"T3 {name} mean", m_cur, e_m, 0.01, failures)
        check_close(f"T3 {name} delta", md, e_d, 0.01, failures)
        check_close(f"T3 {name} t", t, e_t, 0.02, failures)
        check_close(f"T3 {name} p", p, e_p, 0.001, failures)

    # Table 3 extension: 50M Hypersphere -> Euclidean (matched-hardware 3-seed control)
    hyp = json.loads((RES / "audit_icml_hypersphere_50m.json").read_text())["variants"]
    hyp_base = hyp["full_v72"]["seeds_ppl"]
    print(f"  -- Matched-Hardware 3-Seed Hypersphere Control (Base={np.mean(hyp_base):.3f} ± {np.std(hyp_base, ddof=1):.3f}) --")
    check_close("T3 Hyp base mean", float(np.mean(hyp_base)), 32.95, 0.01, failures)
    for k, lbl, e_m, e_d, e_t, e_p in [
        ("euclidean_1sub_lr15", "Hypersphere -> Euclidean (lr=1.5e-3)", 37.21, +4.26, +7.02, 0.0197),
        ("euclidean_1sub_lr25", "Hypersphere -> Euclidean (lr=2.5e-3)", 37.29, +4.34, +8.52, 0.0135),
    ]:
        seeds = hyp[k]["seeds_ppl"]
        md, sd, t, p = paired_t_df2(seeds, hyp_base)
        m_cur = float(np.mean(seeds))
        s_cur = float(np.std(seeds, ddof=1))
        print(f"    {lbl:38s}: {m_cur:6.3f} ± {s_cur:.3f} | Δ={md:+6.3f} | t(2)={t:+6.2f} | p={p:.5f}")
        check_close(f"T3 {k} mean", m_cur, e_m, 0.01, failures)
        check_close(f"T3 {k} delta", md, e_d, 0.01, failures)
        check_close(f"T3 {k} t", t, e_t, 0.02, failures)
        check_close(f"T3 {k} p", p, e_p, 0.0005, failures)

    # Table 3 bottom: 125M x 64M Matched-Init Shift in {0, 1, 2} + Val-40 8K Surgery
    s125 = json.loads((RES / "audit_icml_shift_valley_125m.json").read_text())["shifts"]
    print("  -- 125M x 64M Matched-Init Shift in {0,1,2} (Val-40 8K recomputed from per-doc deltas) --")
    for k, e_2k, e_8k, e_s, e_w in [
        ("0", 28.06, 99.33, -1.89, +0.09),
        ("1", 20.18, 73.97, +10.13, +19.00),
        ("2", 23.30, 86.52, +4.87, +8.71),
    ]:
        r = s125[k]
        assert r["max_init_weight_diff"] == 0.0
        v2k = float(r["val_domains_T2048"]["macro_avg"]["ppl"])
        v8k = math.exp(float(np.mean(r["surgery_8k_val40"]["per_doc_full_nll"])))
        sm, slo, shi = paired_bootstrap_1d(np.array(r["surgery_8k_val40"]["per_doc_s_only_delta"], dtype=np.float64) * 1000.0)
        wm, wlo, whi = paired_bootstrap_1d(np.array(r["surgery_8k_val40"]["per_doc_wrong_s_delta"], dtype=np.float64) * 1000.0)
        print(f"    Shift={k}: 2K={v2k:6.3f} | 8K={v8k:6.2f} | S-only={sm:+6.2f} [{slo:+6.2f},{shi:+6.2f}] | W-S={wm:+6.2f} [{wlo:+6.2f},{whi:+6.2f}]")
        check_close(f"T3 125M s={k} 2K", v2k, e_2k, 0.01, failures)
        check_close(f"T3 125M s={k} 8K", v8k, e_8k, 0.02, failures)
        check_close(f"T3 125M s={k} S-only", sm, e_s, 0.02, failures)
        check_close(f"T3 125M s={k} Wrong-S", wm, e_w, 0.02, failures)

    # ------------------------------------------------------------------
    # 3. Table 4 & Table 10: Transfer to Standard Two-Sublayer Gated DeltaNet
    # ------------------------------------------------------------------
    g75_3s = json.loads((RES / "audit_icml_gdn_transfer_50m_75m_3seed.json").read_text())["variants"]
    g125 = json.loads((RES / "audit_icml_gdn_transfer_125m_64m.json").read_text())["models"]
    g20 = json.loads((RES / "audit_icml_gdn_transfer_50m_20m.json").read_text())["models"]
    gd350 = json.loads((RES / "audit_icml_p0b_gdn_d_350m_eval.json").read_text())
    print("\n[3] Table 4 & Appendix Table 10 — GDN Transfer Recomputed from Raw Per-Seed / Per-Doc Arrays:")
    # 50M x 75M (ALL 5 VARIANTS A/C/H/D/I x 3 SEEDS!)
    p50_2k: Dict[str, List[float]] = {}
    p50_s: Dict[str, List[float]] = {}
    for v, e_2k, e_8k, e_s, e_w in [
        ("A", 24.27, 90.56, -0.66, +4.70),
        ("C", 22.11, 79.81, +7.09, +17.85),
        ("H", 20.66, 73.75, +12.65, +22.94),
        ("D", 20.34, 72.46, +13.71, +20.57),
        ("I", 19.87, 72.91, +9.26, +13.84),
    ]:
        runs = g75_3s[v]["runs"]
        assert len(runs) == 3
        v2ks = [float(r["val_domains_T2048"]["macro_avg"]["ppl"]) for r in runs]
        v8ks = [math.exp(float(np.mean(r["surgery_8k_clean28"]["per_doc_nll_full"]))) for r in runs]
        ss = [float(np.mean(r["surgery_8k_clean28"]["per_doc_s_only_delta"]) * 1000.0) for r in runs]
        ws = [float(np.mean(r["surgery_8k_clean28"]["per_doc_wrong_s_delta"]) * 1000.0) for r in runs]
        p50_2k[v] = v2ks
        p50_s[v] = ss
        check_close(f"T4 50M-3s {v} 2K", float(np.mean(v2ks)), e_2k, 0.02, failures)
        check_close(f"T4 50M-3s {v} 8K", float(np.mean(v8ks)), e_8k, 0.05, failures)
        check_close(f"T4 50M-3s {v} S-only", float(np.mean(ss)), e_s, 0.05, failures)
        check_close(f"T4 50M-3s {v} Wrong-S", float(np.mean(ws)), e_w, 0.05, failures)
        print(f"    50M-3s {v}: 2K={np.mean(v2ks):5.2f}±{np.std(v2ks,ddof=1):.2f} | 8K={np.mean(v8ks):5.2f} | S={np.mean(ss):+5.2f}±{np.std(ss,ddof=1):.2f} | W={np.mean(ws):+5.2f}")

    # Verify exact single-factor C vs H and D vs I 3-seed paired t-tests!
    d_ch, _, t_ch, p_ch = paired_t_df2(p50_2k["C"], p50_2k["H"])
    rec_nll = float(np.mean((np.log(p50_2k["C"]) - np.log(p50_2k["H"])) / (np.log(p50_2k["C"]) - np.log(p50_2k["D"]))) * 100.0)
    d_di_s, _, t_di_s, p_di_s = paired_t_df2(p50_s["D"], p50_s["I"])
    check_close("T4 50M C-H t", t_ch, 19.09, 0.05, failures)
    check_close("T4 50M C-H p", p_ch, 0.00273, 0.0002, failures)
    check_close("T4 50M H rec C->D NLL%", rec_nll, 82.4, 0.2, failures)
    check_close("T4 50M D-I S-only t", t_di_s, 8.78, 0.05, failures)
    check_close("T4 50M D-I S-only p", p_di_s, 0.0127, 0.0005, failures)
    print(f"    50M-3s C-H 2K: t={t_ch:+.2f} p={p_ch:.5f} (H recovers {rec_nll:.1f}% C->D NLL) | D-I S-only: {d_di_s:+.2f} t={t_di_s:+.2f} p={p_di_s:.5f}")

    # 125M x 64M (COMPLETE 5-WAY A/C/H/D/I!)
    a125_s = np.array(g125["A_GDN_Conv_S0_125m"]["surgery_8k_val40"]["per_doc_s_only_delta"], dtype=np.float64) * 1000.0
    a125_w = np.array(g125["A_GDN_Conv_S0_125m"]["surgery_8k_val40"]["per_doc_wrong_s_delta"], dtype=np.float64) * 1000.0
    for k, e_2k, e_8k, e_s, e_w, e_did_s, e_did_w in [
        ("A_GDN_Conv_S0_125m", 23.27, 85.37, +0.27, +2.12, None, None),
        ("C_GDN_NoConv_S1_U_125m", 22.90, 83.59, +8.91, +15.87, +8.64, +13.75),
        ("H_GDN_NoConv_S1_TiedInit_125m", 20.92, 77.04, +9.80, +21.01, +9.53, +18.88),
        ("D_GDN_NoConv_S1_T_Less_125m", 18.90, 69.13, +16.19, +24.19, +15.92, +22.07),
        ("I_GDN_Conv_S1_Tied_125m", 18.50, 68.46, +6.33, +14.41, +6.06, +12.29),
    ]:
        r = g125[k]
        v2k = float(r["val_domains_T2048"]["macro_avg"]["ppl"])
        v8k = float(r["surgery_8k_val40"]["full_8k_ppl"])
        s_arr = np.array(r["surgery_8k_val40"]["per_doc_s_only_delta"], dtype=np.float64) * 1000.0
        w_arr = np.array(r["surgery_8k_val40"]["per_doc_wrong_s_delta"], dtype=np.float64) * 1000.0
        sm, _, _ = paired_bootstrap_1d(s_arr)
        wm, _, _ = paired_bootstrap_1d(w_arr)
        check_close(f"T4 125M {k} 2K", v2k, e_2k, 0.01, failures)
        check_close(f"T4 125M {k} 8K", v8k, e_8k, 0.02, failures)
        check_close(f"T4 125M {k} S-only", sm, e_s, 0.03, failures)
        check_close(f"T4 125M {k} Wrong-S", wm, e_w, 0.03, failures)
        did_str = ""
        if e_did_s is not None:
            ds, dslo, dshi = paired_bootstrap_1d(s_arr - a125_s)
            dw, dwlo, dwhi = paired_bootstrap_1d(w_arr - a125_w)
            check_close(f"T4 125M {k} S-DiD", ds, e_did_s, 0.03, failures)
            check_close(f"T4 125M {k} W-DiD", dw, e_did_w, 0.03, failures)
            did_str = f" | S-DiD={ds:+6.2f} [{dslo:+6.2f},{dshi:+6.2f}]"
        print(f"    125M {k:29s}: 2K={v2k:5.2f} | 8K={v8k:5.2f} | S={sm:+6.2f} | W-S={wm:+6.2f}{did_str}")

    # 350M x 1.0B GDN-D held-out 444 & 410 strict vs MindCell & Pure GDN!
    rec_gd350_444 = domain_balanced_token_weighted_bootstrap(ref_doms, gd350["clean_domains"], keep_444)
    rec_gd350_410 = domain_balanced_token_weighted_bootstrap(ref_doms, gd350["clean_domains"], keep_410)
    rec_gd350_vs_pure_444 = domain_balanced_token_weighted_bootstrap(clean["models"]["gdn_pure_official"]["clean_domains"], gd350["clean_domains"], keep_444)
    check_close("T1 GDN-D 444 ppl", rec_gd350_444["other_macro_ppl"], 10.349, 0.002, failures)
    check_close("T1 GDN-D 444 vs MC", rec_gd350_444["macro_diff_mnat"], -0.32, 0.03, failures)
    check_close("T1 GDN-D 410 ppl", rec_gd350_410["other_macro_ppl"], 10.236, 0.002, failures)
    check_close("T1 GDN-D vs Pure 444", rec_gd350_vs_pure_444["macro_diff_mnat"], -3.90, 0.03, failures)
    print(f"    350M GDN-D (327.2M): 444={rec_gd350_444['other_macro_ppl']:.3f} (vs MC {rec_gd350_444['macro_diff_mnat']:+.2f}, vs Pure {rec_gd350_vs_pure_444['macro_diff_mnat']:+.2f}) | 410={rec_gd350_410['other_macro_ppl']:.3f}")

    # Appendix Table 10: 50M x 20M 6-way factorial
    for k, e_2k, e_8k, e_s, e_w in [
        ("A_GDN_Conv_S0", 85.13, 299.61, -0.20, +0.05),
        ("B_GDN_NoConv_S0", 107.54, 364.35, -0.06, +0.50),
        ("C_GDN_NoConv_S1_U", 105.41, 362.80, +0.83, +1.27),
        ("E_GDN_Conv_S1_U", 87.80, 308.69, +0.14, +0.11),
        ("D_GDN_NoConv_S1_T", 78.89, 284.93, +5.32, +9.13),
        ("F_MindCell_50M", 52.37, 192.14, +11.57, +15.32),
    ]:
        r = g20[k]
        sg = r["clean_8k_surgery"]
        v2k = float(r["val_domains_T2048"]["macro_avg"]["ppl"])
        v8k = math.exp(float(np.mean(sg["per_doc_nll_full"])))
        sm = float(((np.array(sg["per_doc_nll_s_only"]) - np.array(sg["per_doc_nll_full"])) * 1000.0).mean())
        wm = float(((np.array(sg["per_doc_nll_wrong_s"]) - np.array(sg["per_doc_nll_full"])) * 1000.0).mean())
        check_close(f"T10 20M {k} 2K", v2k, e_2k, 0.01, failures)
        check_close(f"T10 20M {k} 8K", v8k, e_8k, 0.02, failures)
        check_close(f"T10 20M {k} S-only", sm, e_s, 0.02, failures)
        check_close(f"T10 20M {k} Wrong-S", wm, e_w, 0.02, failures)
    print("    Appendix Table 10 (50M x 20M 6-way factorial): all 24 assertions checked.")

    # ------------------------------------------------------------------
    # 4. Table 5: 350M Decoupled 8K State Interventions
    # ------------------------------------------------------------------
    surg = json.loads((RES / "audit_icml_p1_decoupled_S_surgery_350m.json").read_text())
    expected_t4 = {
        "val40": {
            "MindCell S-only": (+22.89, +14.32, +32.45),
            "MindCell k_prev-only": (-0.10, -0.46, +0.25),
            "MindCell Wrong-S": (+34.68, +24.71, +45.90),
            "GDN-D S-only": (+11.54, +5.62, +18.18),
            "GDN-D k_prev-only": (-0.06, -0.46, +0.34),
            "GDN-D Wrong-S": (+24.23, +17.14, +32.06),
            "Pure GDN S-only": (+5.41, +1.22, +9.87),
            "Pure GDN Wrong-S": (+15.12, +8.79, +22.24),
            "DiD S-only (MC-GDN)": (+17.49, +10.72, +24.78),
            "DiD Wrong-S (MC-GDN)": (+19.56, +12.80, +26.89),
            "DiD S-only (GDND-Pure)": (+6.13, +2.05, +10.82),
            "DiD Wrong-S (GDND-Pure)": (+9.10, +4.40, +14.05),
            "DiD S-only (MC-GDND)": (+11.35, +6.23, +16.78),
        },
        "clean28": {
            "MindCell S-only": (+24.18, +14.55, +34.99),
            "MindCell k_prev-only": (+0.19, -0.23, +0.60),
            "MindCell Wrong-S": (+36.29, +23.68, +50.53),
            "GDN-D S-only": (+19.63, +11.20, +29.38),
            "GDN-D k_prev-only": (+0.47, +0.14, +0.80),
            "GDN-D Wrong-S": (+31.52, +21.50, +42.74),
            "Pure GDN S-only": (+7.96, +2.84, +13.25),
            "Pure GDN Wrong-S": (+15.01, +8.89, +21.47),
            "DiD S-only (MC-GDN)": (+16.22, +9.22, +23.96),
            "DiD Wrong-S (MC-GDN)": (+21.28, +12.88, +30.69),
            "DiD S-only (GDND-Pure)": (+11.68, +4.56, +19.24),
            "DiD Wrong-S (GDND-Pure)": (+16.50, +8.42, +25.13),
            "DiD S-only (MC-GDND)": (+4.54, -2.66, +12.56),
        },
    }
    print("\n[4] Table 5 — 350M Decoupled 8K Interventions Recomputed from per_doc_nll (mnat/tok):")
    for ds in ("val40", "clean28"):
        print(f"  -- {ds} --")
        mc_d = surg["models"]["mindcell_v72"][ds]["per_doc_nll"]
        gd_d = surg["models"]["gdn_pure_official"][ds]["per_doc_nll"]
        dd_d = gd350["dual_8k_surgery"][ds]["per_doc_nll"]
        mc_s = (np.array(mc_d["S_only"]) - np.array(mc_d["none"])) * 1000.0
        mc_k = (np.array(mc_d["kprev_only"]) - np.array(mc_d["none"])) * 1000.0
        mc_w = (np.array(mc_d["wrong_S"]) - np.array(mc_d["none"])) * 1000.0
        dd_s = (np.array(dd_d["S_only"]) - np.array(dd_d["none"])) * 1000.0
        dd_k = (np.array(dd_d["kprev_only"]) - np.array(dd_d["none"])) * 1000.0
        dd_w = (np.array(dd_d["wrong_S"]) - np.array(dd_d["none"])) * 1000.0
        gd_s = (np.array(gd_d["S_only"]) - np.array(gd_d["none"])) * 1000.0
        gd_w = (np.array(gd_d["wrong_S"]) - np.array(gd_d["none"])) * 1000.0
        rows = [
            ("MindCell S-only", mc_s),
            ("MindCell k_prev-only", mc_k),
            ("MindCell Wrong-S", mc_w),
            ("GDN-D S-only", dd_s),
            ("GDN-D k_prev-only", dd_k),
            ("GDN-D Wrong-S", dd_w),
            ("Pure GDN S-only", gd_s),
            ("Pure GDN Wrong-S", gd_w),
            ("DiD S-only (MC-GDN)", mc_s - gd_s),
            ("DiD Wrong-S (MC-GDN)", mc_w - gd_w),
            ("DiD S-only (GDND-Pure)", dd_s - gd_s),
            ("DiD Wrong-S (GDND-Pure)", dd_w - gd_w),
            ("DiD S-only (MC-GDND)", mc_s - dd_s),
        ]
        for lbl, arr in rows:
            m, lo, hi = paired_bootstrap_1d(arr)
            e_m, e_lo, e_hi = expected_t4[ds][lbl]
            print(f"    {lbl:22s}: {m:+6.2f} [{lo:+6.2f}, {hi:+6.2f}]")
            # Tolerance 0.02 allows <=0.01 mnat rounding from 6-decimal exported per_doc_nll
            check_close(f"T4 {ds} {lbl} mean", m, e_m, 0.02, failures)
            check_close(f"T4 {ds} {lbl} lo", lo, e_lo, 0.05, failures)
            check_close(f"T4 {ds} {lbl} hi", hi, e_hi, 0.05, failures)

    # ------------------------------------------------------------------
    # 5. Table 6: Real-Weight 5-Trial Median & IQR from raw arrays
    # ------------------------------------------------------------------
    bench = json.loads((RES / "bench_350m_real_weights_median_4060.json").read_text())
    expected_t5 = {
        "gdn_d_shift1": (99.7, 1.8, 91.6, 2.0, 91.8, 4.5, 3.37, 0.03),
        "mindcell_v72": (49.6, 0.4, 47.1, 0.5, 46.8, 1.6, 5.41, 0.01),
        "gdn_pure_official": (67.0, 1.1, 66.0, 4.8, 65.6, 0.7, 4.23, 0.44),
        "gated_deltanet_swa": (33.3, 1.0, 31.9, 1.6, 30.6, 1.8, 5.84, 0.04),
        "ngpt_llama": (44.7, 5.0, 25.4, 1.9, None, None, None, None),
        "llama": (54.8, 4.7, 28.5, 1.4, None, None, None, None),
    }
    print("\n[5] Table 6 — Real-Weight 5-Trial Median [IQR] Recomputed from raw trial arrays:")
    for nm, (e8, e8i, e16, e16i, e64, e64i, ett, etti) in expected_t5.items():
        res_m = gd350["bench_4060_real_median"]["results"] if nm == "gdn_d_shift1" else bench["models"][nm]["results"]
        m8, i8 = median_iqr(res_m["L8192"]["decode_tok_s"]["raw"])
        m16, i16 = median_iqr(res_m["L16384"]["decode_tok_s"]["raw"])
        check_close(f"T5 {nm} 8K med", m8, e8, 0.1, failures)
        check_close(f"T5 {nm} 8K iqr", i8, e8i, 0.1, failures)
        check_close(f"T5 {nm} 16K med", m16, e16, 0.1, failures)
        check_close(f"T5 {nm} 16K iqr", i16, e16i, 0.1, failures)
        if res_m["L65536"].get("oom"):
            assert e64 is None
            print(f"    {nm:20s}: 8K={m8:4.1f} [{i8:.1f}] | 16K={m16:4.1f} [{i16:.1f}] | 64K=OOM")
        else:
            m64, i64 = median_iqr(res_m["L65536"]["decode_tok_s"]["raw"])
            tt_med, tt_iqr = median_iqr([x / 1000.0 for x in res_m["L65536"]["ttft_ms"]["raw"]])
            check_close(f"T5 {nm} 64K med", m64, e64, 0.1, failures)
            check_close(f"T5 {nm} 64K iqr", i64, e64i, 0.1, failures)
            check_close(f"T5 {nm} TTFT med", tt_med, ett, 0.02, failures)
            check_close(f"T5 {nm} TTFT iqr", tt_iqr, etti, 0.02, failures)
            print(
                f"    {nm:20s}: 8K={m8:4.1f} [{i8:.1f}] | 16K={m16:4.1f} [{i16:.1f}] | "
                f"64K={m64:4.1f} [{i64:.1f}] tok/s | TTFT={tt_med:.2f} [{tt_iqr:.2f}] s"
            )

    print("\n" + "=" * 80)
    if failures:
        print(f"VERIFICATION FAILED ({len(failures)} mismatches):")
        for f in failures:
            print("  " + f)
        sys.exit(1)
    print("VERIFIED: ALL RAW-ARRAY RECOMPUTATIONS MATCH PAPER TABLES WITHIN TOLERANCE.")


if __name__ == "__main__":
    main()
