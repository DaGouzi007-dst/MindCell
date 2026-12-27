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
  3. Table 3 (50M x 32M 3-seed ablations & matched-init Shift=0/1/2):
     Recomputed from raw per-seed PPL arrays via exact Student-t (df=2).
  4. Table 4 (350M decoupled S-only, k_prev-only, Wrong-S, and paired DiDs on Val-40 & Held-out-28):
     Recomputed from raw `per_doc_nll` arrays via 10,000-resample paired Bootstrap.
  5. Table 5 (Real-weight 5-trial streaming inference median & IQR on RTX 4060 8GB):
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

    # ------------------------------------------------------------------
    # 3. Table 4: 350M Decoupled 8K State Interventions
    # ------------------------------------------------------------------
    surg = json.loads((RES / "audit_icml_p1_decoupled_S_surgery_350m.json").read_text())
    expected_t4 = {
        "val40": {
            "MindCell S-only": (+22.89, +14.32, +32.45),
            "MindCell k_prev-only": (-0.10, -0.46, +0.25),
            "MindCell Wrong-S": (+34.68, +24.71, +45.90),
            "Pure GDN S-only": (+5.41, +1.22, +9.87),
            "Pure GDN Wrong-S": (+15.12, +8.79, +22.24),
            "DiD S-only (MC-GDN)": (+17.49, +10.72, +24.78),
            "DiD Wrong-S (MC-GDN)": (+19.56, +12.80, +26.89),
        },
        "clean28": {
            "MindCell S-only": (+24.18, +14.55, +34.99),
            "MindCell k_prev-only": (+0.19, -0.23, +0.60),
            "MindCell Wrong-S": (+36.29, +23.68, +50.53),
            "Pure GDN S-only": (+7.96, +2.84, +13.25),
            "Pure GDN Wrong-S": (+15.01, +8.89, +21.47),
            "DiD S-only (MC-GDN)": (+16.22, +9.22, +23.96),
            "DiD Wrong-S (MC-GDN)": (+21.28, +12.88, +30.69),
        },
    }
    print("\n[3] Table 4 — 350M Decoupled 8K Interventions Recomputed from per_doc_nll (mnat/tok):")
    for ds in ("val40", "clean28"):
        print(f"  -- {ds} --")
        mc_d = surg["models"]["mindcell_v72"][ds]["per_doc_nll"]
        gd_d = surg["models"]["gdn_pure_official"][ds]["per_doc_nll"]
        mc_s = (np.array(mc_d["S_only"]) - np.array(mc_d["none"])) * 1000.0
        mc_k = (np.array(mc_d["kprev_only"]) - np.array(mc_d["none"])) * 1000.0
        mc_w = (np.array(mc_d["wrong_S"]) - np.array(mc_d["none"])) * 1000.0
        gd_s = (np.array(gd_d["S_only"]) - np.array(gd_d["none"])) * 1000.0
        gd_w = (np.array(gd_d["wrong_S"]) - np.array(gd_d["none"])) * 1000.0
        rows = [
            ("MindCell S-only", mc_s),
            ("MindCell k_prev-only", mc_k),
            ("MindCell Wrong-S", mc_w),
            ("Pure GDN S-only", gd_s),
            ("Pure GDN Wrong-S", gd_w),
            ("DiD S-only (MC-GDN)", mc_s - gd_s),
            ("DiD Wrong-S (MC-GDN)", mc_w - gd_w),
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
    # 4. Table 5: Real-Weight 5-Trial Median & IQR from raw arrays
    # ------------------------------------------------------------------
    bench = json.loads((RES / "bench_350m_real_weights_median_4060.json").read_text())
    expected_t5 = {
        "mindcell_v72": (49.6, 0.4, 47.1, 0.5, 46.8, 1.6, 5.41, 0.01),
        "gdn_pure_official": (67.0, 1.1, 66.0, 4.8, 65.6, 0.7, 4.23, 0.44),
        "gated_deltanet_swa": (33.3, 1.0, 31.9, 1.6, 30.6, 1.8, 5.84, 0.04),
        "ngpt_llama": (44.7, 5.0, 25.4, 1.9, None, None, None, None),
        "llama": (54.8, 4.7, 28.5, 1.4, None, None, None, None),
    }
    print("\n[4] Table 5 — Real-Weight 5-Trial Median [IQR] Recomputed from raw trial arrays:")
    for nm, (e8, e8i, e16, e16i, e64, e64i, ett, etti) in expected_t5.items():
        res_m = bench["models"][nm]["results"]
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
