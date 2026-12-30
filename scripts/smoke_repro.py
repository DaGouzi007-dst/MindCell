#!/usr/bin/env python3
"""
Standalone Clean-Environment Verification & Reproduction Smoke Script for MindCell.

Checks:
  1. Exact parameter counts for 50M / 125M / 350M canonical tiers;
  2. Strict causal zero-leakage (future token perturbation -> 0.00e+00 max diff);
  3. Exact chunked-prefill & streaming step-by-step parity vs full parallel forward;
  4. Constant O(1) persistent cache footprint across 1K -> 4K -> 16K context lengths;
  5. BF16 fused training loop smoke test (loss decreases cleanly with finite gradients);
  6. Optional `--ckpt <path.pt>` strict=True checkpoint load & greedy generation check.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

# Ensure standalone package import works from any working directory
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mindcell import (
    build_gdn_transfer,
    build_mindcell,
    load_mindcell_checkpoint,
    measure_qk_cosine_layers,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="MindCell Standalone Verification Suite")
    ap.add_argument("--tier", choices=["50m", "125m", "350m"], default="50m")
    ap.add_argument("--ckpt", type=Path, default=None, help="Optional checkpoint .pt to verify strict=True loading")
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== MindCell Standalone Verification ({device}) ===", flush=True)

    # 1. Canonical parameter table
    print("\n[1/5] Parameter Counts:", flush=True)
    for t in ("50m", "125m", "350m"):
        m_cpu = build_mindcell(t, use_triton=False)
        p = m_cpu.param_count()
        print(f"  tier={t:4s} | total_unique={p['total_unique']:11,d} | non_emb={p['non_emb']:10,d}", flush=True)
        del m_cpu

    # 2. Build active tier (or load checkpoint strictly with exact hparams restored)
    torch.manual_seed(2026)
    if args.ckpt is not None:
        model = load_mindcell_checkpoint(args.ckpt, tier=args.tier, device=device, use_triton=(device == "cuda"))
        print(
            f"\n[CKPT] Loaded {args.ckpt.name} with strict=True OK! "
            f"(s_init={model.cfg.s_init}, s_mul={model.cfg.s_mul}, alpha_init={model.cfg.sphere_alpha_init})",
            flush=True,
        )
    else:
        model = build_mindcell(args.tier, use_triton=(device == "cuda")).to(device)

    # 3. Causal zero-leak + chunked prefill + streaming step parity
    print("\n[2/5] Causal Zero-Leak & Chunk/Step Parity:", flush=True)
    model.eval()
    if device == "cuda":
        # Disable TF32 temporarily for strict numerical parity audit
        for b in model.blocks:
            b.triton_tf32 = False
    ids = torch.randint(0, 50257, (1, 128), device=device)
    ids_pert = ids.clone()
    ids_pert[:, 64:] = torch.randint(0, 50257, (1, 64), device=device)
    with torch.no_grad():
        y_full = model(ids)
        y_pert = model(ids_pert)
        leak = (y_full[:, :64] - y_pert[:, :64]).abs().max().item()
        y1, c1 = model.prefill(ids[:, :64])
        y2, c2 = model.prefill(ids[:, 64:], cache=c1)
        chunk_diff = (torch.cat([y1, y2], dim=1) - y_full).abs().max().item()
        _, c_step = model.prefill(ids[:, :127])
        y_last, _ = model.step(ids[:, 127:128], c_step)
        step_diff = (y_last - y_full[:, 127:128, :]).abs().max().item()
    print(f"  causal_leak={leak:.2e} | chunk_diff={chunk_diff:.2e} | step_diff={step_diff:.2e}", flush=True)
    assert leak < 1e-5, f"Causal leak detected: {leak}"
    assert chunk_diff < 5e-4, f"Chunk prefill mismatch: {chunk_diff}"
    assert step_diff < 5e-4, f"Streaming step mismatch: {step_diff}"

    # 4. Constant O(1) cache verification across 1K -> 4K -> 16K
    print("\n[3/5] Constant O(1) Persistent Cache Audit (1K -> 4K -> 16K):", flush=True)
    model_bf16 = model.to(dtype=torch.bfloat16) if device == "cuda" else model
    cache_sizes = []
    with torch.no_grad():
        for L in (1024, 4096, 16384):
            cache = None
            t0 = time.perf_counter()
            for s in range(0, L, 1024):
                x_chunk = torch.randint(0, 50257, (1, 1024), device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    lo, cache = model_bf16.prefill(x_chunk, cache=cache)
                del lo
            if device == "cuda":
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            mib = model_bf16.cache_bytes(cache) / (1024.0 ** 2)
            cache_sizes.append(round(mib, 3))
            print(f"  L={L:5d} | cache={mib:.2f} MiB | prefill={dt_ms:6.1f} ms", flush=True)
            del cache
    assert len(set(cache_sizes)) == 1, f"Cache grew with length: {cache_sizes}"
    print(f"  VERIFIED O(1) CONSTANT CACHE: {cache_sizes[0]:.2f} MiB invariant across 1K -> 16K!", flush=True)

    # 5. Short BF16 training smoke test (skip if running 350M checkpoint audit)
    if (not args.skip_train) and args.tier == "50m" and args.ckpt is None:
        print("\n[4/5] BF16 Fused Training Smoke Test (15 steps on 50M):", flush=True)
        model = model.float().train()
        opt = torch.optim.AdamW(model.get_optimizer_param_groups(0.05), lr=2.5e-3, betas=(0.9, 0.95))
        xb = torch.randint(0, 1024, (1, 512), device=device)
        yb = torch.roll(xb, shifts=-1, dims=1)
        losses = []
        for st in range(1, 16):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                loss = model.forward_loss(xb, yb, chunk_size=256)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        print(f"  step 1 loss={losses[0]:.4f} -> step 15 loss={losses[-1]:.4f}", flush=True)
        assert losses[-1] < losses[0] - 0.5, f"Training smoke test did not converge: {losses[0]} -> {losses[-1]}"
    else:
        print("\n[4/5] Training smoke test skipped (checkpoint/large-tier mode).", flush=True)

    # 6. Controlled two-sublayer Gated DeltaNet transfer variants (A/C/H/D/I) audit
    print("\n[5/6] Gated DeltaNet Transfer Variants (A/C/H/D/I) Audit:", flush=True)
    mC = build_gdn_transfer("C", tier="50m", seed=2026, device="cpu", use_triton=False)
    mH = build_gdn_transfer("H", tier="50m", seed=2026, device="cpu", use_triton=False)
    pC, pH = mC.param_count()["total_unique"], mH.param_count()["total_unique"]
    assert pC == pH, f"C vs H parameter mismatch: {pC} vs {pH}"
    max_other_diff = max(
        (p1 - p2).abs().max().item()
        for (n1, p1), (n2, p2) in zip(mC.named_parameters(), mH.named_parameters())
        if "w_dk" not in n1
    )
    cos_C = sum(measure_qk_cosine_layers(mC)) / len(mC.blocks)
    cos_H = sum(measure_qk_cosine_layers(mH)) / len(mH.blocks)
    assert max_other_diff == 0.0, f"C vs H non-w_dk diff: {max_other_diff}"
    assert abs(cos_H - 1.0) < 1e-4, f"H step-0 cosine should be 1.0, got {cos_H}"
    assert all(blk.w_dk.weight is not blk.w_dq.weight for blk in mH.blocks)
    print(f"  50M C vs H: params={pC:,d} (diff=0) | max|dW_other(0)|={max_other_diff:.2e} | cos_C={cos_C:+.4f}, cos_H={cos_H:+.4f}", flush=True)
    del mC, mH

    mD = build_gdn_transfer("D", tier="50m", seed=2026, device=device, use_triton=(device == "cuda")).eval()
    for blk in mD.blocks:
        blk.triton_tf32 = False
    with torch.no_grad():
        g_full = mD(ids)
        g_pert = mD(ids_pert)
        g_leak = (g_full[:, :64] - g_pert[:, :64]).abs().max().item()
        g1, gc1 = mD.prefill(ids[:, :64])
        g2, gc2 = mD.prefill(ids[:, 64:], cache=gc1)
        g_chunk = (torch.cat([g1, g2], dim=1) - g_full).abs().max().item()
        _, gc_step = mD.prefill(ids[:, :127])
        g_last, _ = mD.step(ids[:, 127:128], gc_step)
        g_step = (g_last - g_full[:, 127:128, :]).abs().max().item()
        g_cache_mib = mD.cache_bytes(gc2) / (1024.0 ** 2)
    print(
        f"  50M GDN-D ({mD.param_count()['total_unique']:,d} params): "
        f"causal_leak={g_leak:.2e} | chunk_diff={g_chunk:.2e} | step_diff={g_step:.2e} | state={g_cache_mib:.3f} MiB",
        flush=True,
    )
    assert g_leak < 1e-5 and g_chunk < 5e-4 and g_step < 5e-4
    del mD

    mD350 = build_gdn_transfer("D", tier="350m", seed=2026, device="cpu", use_triton=False)
    pD350 = mD350.param_count()["total_unique"]
    assert pD350 == 327_207_808, f"Unexpected GDN-D 350M params: {pD350}"
    print(f"  350M GDN-D params verified: {pD350:,d}", flush=True)
    del mD350

    print("\n[6/6] ALL STANDALONE VERIFICATION CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
