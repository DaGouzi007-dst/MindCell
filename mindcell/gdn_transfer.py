"""
Matched-Kernel Euclidean Two-Sublayer Gated DeltaNet Transfer Variants (A / C / H / D / I).

Implements the five controlled two-sublayer Gated DeltaNet variants evaluated in Table 4
(50M x 75M 3-seed, 125M x 64M, and 350M x 1.0B A vs D) and Appendix Table 10:
  - A (Base GDN):        ShortConv1d(k=4)+SiLU, untied W_q/W_k, shift=0, write-first
  - C (Untied-Rand):     NoConv (no ShortConv1d/SiLU), untied W_q/W_k, shift=1, read-before-write
  - H (TiedInit-only):   Identical to C (exact 0 parameter diff), with step-0 copy W_k(0) := W_q(0)
                         followed by independent updates during training
  - D (GDN-D, Shared):   NoConv, permanently shared W_q=W_k, shift=1, read-before-write
  - I (Conv, Shared):    ShortConv1d(k=4)+SiLU, permanently shared W_q=W_k, shift=1, read-before-write

Shares the exact Triton WY-Delta engine (`wy_delta_read_first_triton` and `assoc_step_one_triton`)
used by MindCell, with a pure-PyTorch FP32 fallback for CPU verification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .triton_wy_ops import (
        _GPU_HAS_BF16,
        assoc_step_one_triton,
        wy_delta_read_first_triton,
    )
    _HAS_TRITON_OPS = True
except Exception:
    _GPU_HAS_BF16 = False
    assoc_step_one_triton = None
    wy_delta_read_first_triton = None
    _HAS_TRITON_OPS = False


@dataclass
class GDNTransferConfig:
    vocab_size: int = 50304
    d_model: int = 512
    n_layers: int = 8
    delta_n_heads: int = 4
    delta_d_k: int = 128
    delta_d_v: int = 64
    conv_kernel: int = 4
    d_ff: int = 1472
    use_conv: bool = True       # Toggles coupled ShortConv1d(k=4) + SiLU on Q/K/V
    tied_qk: bool = False       # Permanently shares W_q and W_k projections
    key_shift: int = 0          # 0 (same-step) or 1 (predecessor write key)
    write_first: bool = True    # True for baseline A; False (read-before-write) for C/H/D/I
    use_triton: bool = True
    triton_chunk_size: int = 32
    triton_tf32: bool = True


class _RMSNormLearn(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return (x.float() / rms).to(x.dtype) * self.weight


def _causal_dw_conv1d(
    x: torch.Tensor,
    conv: nn.Conv1d,
    conv_state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Strictly causal depthwise 1D convolution with streaming state concatenation."""
    B, T, C = x.shape
    K = conv.kernel_size[0]
    xt = x.transpose(1, 2)
    if conv_state is None:
        x_pad = F.pad(xt, (K - 1, 0))
    else:
        x_pad = torch.cat([conv_state.to(xt.dtype), xt], dim=2)
    y = F.conv1d(x_pad, conv.weight, conv.bias, groups=C)
    new_state = x_pad[:, :, -(K - 1):].contiguous()
    return y.transpose(1, 2), new_state


def _wy_delta_write_first(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    la: torch.Tensor,
    bt: torch.Tensor,
    S_init: Optional[torch.Tensor],
    chunk_size: int,
    use_triton: bool,
    use_tf32: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Write-first Gated DeltaNet (`o_t = S_t^T q_t`) via exact 1-step shift identity on the shared WY kernel."""
    B, H, T, dk = q.shape
    dv = v.size(-1)
    T1 = T + 1
    pad = (chunk_size - (T1 % chunk_size)) % chunk_size

    if use_triton and q.is_cuda and _HAS_TRITON_OPS:
        q_ext = F.pad(q, (0, 0, 1, pad))
        k_ext = F.pad(k, (0, 0, 0, 1 + pad))
        v_ext = F.pad(v, (0, 0, 0, 1 + pad))
        la_ext = F.pad(la, (0, 1 + pad), value=0.0)
        bt_ext = F.pad(bt, (0, 1 + pad), value=0.0)
        Nc = (T1 + pad) // chunk_size
        r_all, S_end = wy_delta_read_first_triton(
            q_ext.view(B, H, Nc, chunk_size, dk),
            k_ext.view(B, H, Nc, chunk_size, dk),
            v_ext.view(B, H, Nc, chunk_size, dv),
            la_ext.view(B, H, Nc, chunk_size),
            bt_ext.view(B, H, Nc, chunk_size),
            S_init,
            use_tf32=use_tf32,
        )
        return r_all[:, :, 1:T + 1, :], S_end

    state = torch.zeros((B, H, dk, dv), device=q.device, dtype=torch.float32) if S_init is None else S_init.float()
    qf, kf, vf = q.float(), k.float(), v.float()
    al = torch.exp(la.float())
    bf = bt.float()
    outs = []
    for t in range(T):
        S_dec = al[:, :, t].unsqueeze(-1).unsqueeze(-1) * state
        pred = torch.einsum("bhk,bhkv->bhv", kf[:, :, t], S_dec)
        state = S_dec + (bf[:, :, t].unsqueeze(-1) * (vf[:, :, t] - pred)).unsqueeze(-2) * kf[:, :, t].unsqueeze(-1)
        outs.append(torch.einsum("bhk,bhkv->bhv", qf[:, :, t], state))
    return torch.stack(outs, dim=2).to(v.dtype), state


def _wy_delta_read_first_padded(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    la: torch.Tensor,
    bt: torch.Tensor,
    S_init: Optional[torch.Tensor],
    chunk_size: int,
    use_triton: bool,
    use_tf32: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Read-before-write WY-Delta (`r_t = S_{t-1}^T q_t`, structurally zero same-step read-back)."""
    B, H, T, dk = q.shape
    dv = v.size(-1)
    if use_triton and q.is_cuda and _HAS_TRITON_OPS:
        C = int(chunk_size)
        pad = (C - (T % C)) % C
        if pad > 0:
            q_p = F.pad(q, (0, 0, 0, pad))
            k_p = F.pad(k, (0, 0, 0, pad))
            v_p = F.pad(v, (0, 0, 0, pad))
            la_p = F.pad(la, (0, pad), value=0.0)
            bt_p = F.pad(bt, (0, pad), value=0.0)
        else:
            q_p, k_p, v_p, la_p, bt_p = q, k, v, la, bt
        Nc = (T + pad) // C
        fast_bf16 = bool(use_tf32 and _GPU_HAS_BF16)
        wy_dt = torch.bfloat16 if fast_bf16 else torch.float32
        r_pad, S_end = wy_delta_read_first_triton(
            q_p.to(wy_dt).view(B, H, Nc, C, dk),
            k_p.to(wy_dt).view(B, H, Nc, C, dk),
            v_p.to(wy_dt).view(B, H, Nc, C, dv),
            la_p.float().view(B, H, Nc, C),
            bt_p.float().view(B, H, Nc, C),
            None if S_init is None else S_init.float(),
            use_tf32=use_tf32,
        )
        return r_pad[:, :, :T, :].to(v.dtype), S_end.float()

    state = torch.zeros((B, H, dk, dv), device=q.device, dtype=torch.float32) if S_init is None else S_init.float()
    qf, kf, vf = q.float(), k.float(), v.float()
    al = torch.exp(la.float())
    bf = bt.float()
    outs = []
    for t in range(T):
        outs.append(torch.einsum("bhk,bhkv->bhv", qf[:, :, t], state))
        S_dec = al[:, :, t].unsqueeze(-1).unsqueeze(-1) * state
        pred = torch.einsum("bhk,bhkv->bhv", kf[:, :, t], S_dec)
        state = S_dec + (bf[:, :, t].unsqueeze(-1) * (vf[:, :, t] - pred)).unsqueeze(-2) * kf[:, :, t].unsqueeze(-1)
    return torch.stack(outs, dim=2).to(v.dtype), state


class GDNTransferBlock(nn.Module):
    """Standard Euclidean two-sublayer Gated DeltaNet + SwiGLU FFN with controlled toggles."""

    def __init__(self, cfg: GDNTransferConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.d_model = d
        self.H_d, self.dk, self.dv = cfg.delta_n_heads, cfg.delta_d_k, cfg.delta_d_v
        self.use_conv = bool(cfg.use_conv)
        self.tied_qk = bool(cfg.tied_qk)
        self.key_shift = int(cfg.key_shift)
        self.write_first = bool(cfg.write_first)
        self.use_triton = bool(cfg.use_triton)
        self.triton_chunk_size = int(cfg.triton_chunk_size)
        self.triton_tf32 = bool(cfg.triton_tf32)

        assert self.key_shift in (0, 1)
        if self.key_shift == 1:
            assert not self.write_first, "Shift=1 uses read-before-write scheduling"

        self.norm1 = _RMSNormLearn(d)
        self.w_dq = nn.Linear(d, self.H_d * self.dk, bias=False)
        self.w_dk = None if self.tied_qk else nn.Linear(d, self.H_d * self.dk, bias=False)
        self.w_dv = nn.Linear(d, self.H_d * self.dv, bias=False)
        self.w_dg = nn.Linear(d, self.H_d * self.dv, bias=False)
        self.w_da = nn.Linear(d, self.H_d, bias=True)
        self.w_db = nn.Linear(d, self.H_d, bias=True)
        self.w_do = nn.Linear(self.H_d * self.dv, d, bias=False)

        if self.use_conv:
            K = cfg.conv_kernel
            self.conv_q = nn.Conv1d(self.H_d * self.dk, self.H_d * self.dk, kernel_size=K, groups=self.H_d * self.dk, bias=True)
            self.conv_k = None if self.tied_qk else nn.Conv1d(self.H_d * self.dk, self.H_d * self.dk, kernel_size=K, groups=self.H_d * self.dk, bias=True)
            self.conv_v = nn.Conv1d(self.H_d * self.dv, self.H_d * self.dv, kernel_size=K, groups=self.H_d * self.dv, bias=True)
        else:
            self.conv_q = None
            self.conv_k = None
            self.conv_v = None

        self.delta_o_norm = _RMSNormLearn(self.dv)

        self.norm2 = _RMSNormLearn(d)
        self.w_gate = nn.Linear(d, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(d, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, d, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        std_in = 0.02 * math.sqrt(384.0 / float(self.d_model))
        std_res = std_in / math.sqrt(2.0 * max(1, self.cfg.n_layers))
        in_lins = [self.w_dq, self.w_dv, self.w_dg, self.w_gate, self.w_up]
        if self.w_dk is not None:
            in_lins.append(self.w_dk)
        for lin in in_lins:
            nn.init.normal_(lin.weight, 0.0, std_in)
        for lin in (self.w_do, self.w_down):
            nn.init.normal_(lin.weight, 0.0, std_res)
        nn.init.normal_(self.w_da.weight, 0.0, 0.01)
        self.w_da.bias.data.copy_(torch.linspace(2.5, 6.5, self.H_d) if self.H_d > 1 else torch.tensor([4.5]))
        nn.init.normal_(self.w_db.weight, 0.0, 0.01)
        nn.init.zeros_(self.w_db.bias)

    def forward_seq(
        self,
        x: torch.Tensor,
        cache_in: Optional[Dict[str, torch.Tensor]] = None,
        return_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, _ = x.shape
        H_d, dk, dv = self.H_d, self.dk, self.dv
        h1 = self.norm1(x)

        cq_new = ck_new = cv_new = None
        if self.use_conv:
            dq_raw, cq_new = _causal_dw_conv1d(self.w_dq(h1), self.conv_q, None if cache_in is None else cache_in.get("conv_q"))
            dq = F.normalize(F.silu(dq_raw).view(B, T, H_d, dk).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
            if self.tied_qk:
                dk_base = dq
            else:
                dk_raw, ck_new = _causal_dw_conv1d(self.w_dk(h1), self.conv_k, None if cache_in is None else cache_in.get("conv_k"))
                dk_base = F.normalize(F.silu(dk_raw).view(B, T, H_d, dk).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
            dv_raw, cv_new = _causal_dw_conv1d(self.w_dv(h1), self.conv_v, None if cache_in is None else cache_in.get("conv_v"))
            dv_t = F.silu(dv_raw).view(B, T, H_d, dv).transpose(1, 2)
        else:
            dq = F.normalize(self.w_dq(h1).view(B, T, H_d, dk).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
            if self.tied_qk:
                dk_base = dq
            else:
                dk_base = F.normalize(self.w_dk(h1).view(B, T, H_d, dk).transpose(1, 2).float(), p=2, dim=-1, eps=1e-6).to(x.dtype)
            dv_t = self.w_dv(h1).view(B, T, H_d, dv).transpose(1, 2)

        k_prev_new = None
        if self.key_shift == 0:
            dk_t = dk_base
        else:
            k_prev_in = None if cache_in is None else cache_in.get("k_prev")
            prefix = torch.zeros((B, H_d, 1, dk), device=x.device, dtype=dk_base.dtype) if k_prev_in is None else k_prev_in.to(dk_base.dtype)
            dk_t = torch.cat([prefix, dk_base[:, :, :-1, :]], dim=2) if T > 1 else prefix
            k_prev_new = dk_base[:, :, -1:, :].float().contiguous()

        dg = F.silu(self.w_dg(h1)).view(B, T, H_d, dv)
        a_logits = self.w_da(h1).transpose(1, 2).float()
        la = F.logsigmoid(a_logits)
        bt = 2.0 * torch.sigmoid(self.w_db(h1).transpose(1, 2).float())
        S_in = None if cache_in is None else cache_in["S"]

        if T == 1 and S_in is not None:
            S_prev = S_in.float()
            q0 = dq[:, :, 0, :].float()
            k0 = dk_t[:, :, 0, :].float()
            v0 = dv_t[:, :, 0, :].float()
            al0 = torch.sigmoid(a_logits[:, :, 0])
            bt0 = bt[:, :, 0]
            if self.write_first:
                S_dec = al0.unsqueeze(-1).unsqueeze(-1) * S_prev
                pred = torch.einsum("bhk,bhkv->bhv", k0, S_dec)
                S_end = S_dec + (bt0.unsqueeze(-1) * (v0 - pred)).unsqueeze(-2) * k0.unsqueeze(-1)
                r = torch.einsum("bhk,bhkv->bhv", q0, S_end).unsqueeze(2).to(x.dtype)
            else:
                if self.use_triton and x.is_cuda and _HAS_TRITON_OPS and not torch.is_grad_enabled():
                    r_s, S_end = assoc_step_one_triton(q0, k0, v0, al0, bt0, S_prev, readonly=False)
                    r = r_s.unsqueeze(2).to(x.dtype)
                else:
                    r = torch.einsum("bhk,bhkv->bhv", q0, S_prev).unsqueeze(2).to(x.dtype)
                    S_dec = al0.unsqueeze(-1).unsqueeze(-1) * S_prev
                    pred = torch.einsum("bhk,bhkv->bhv", k0, S_dec)
                    S_end = S_dec + (bt0.unsqueeze(-1) * (v0 - pred)).unsqueeze(-2) * k0.unsqueeze(-1)
        elif self.write_first:
            r, S_end = _wy_delta_write_first(
                dq, dk_t, dv_t, la, bt, S_in,
                chunk_size=self.triton_chunk_size, use_triton=self.use_triton, use_tf32=self.triton_tf32,
            )
        else:
            r, S_end = _wy_delta_read_first_padded(
                dq, dk_t, dv_t, la, bt, S_in,
                chunk_size=self.triton_chunk_size, use_triton=self.use_triton, use_tf32=self.triton_tf32,
            )

        r = self.delta_o_norm(r.transpose(1, 2).to(x.dtype)) * dg
        a_delta = self.w_do(r.reshape(B, T, H_d * dv))

        x = x + a_delta
        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))

        if not return_cache:
            return x, None
        out_cache: Dict[str, torch.Tensor] = {"S": S_end.float().contiguous()}
        if cq_new is not None:
            out_cache["conv_q"] = cq_new
        if ck_new is not None:
            out_cache["conv_k"] = ck_new
        if cv_new is not None:
            out_cache["conv_v"] = cv_new
        if k_prev_new is not None:
            out_cache["k_prev"] = k_prev_new
        return x, out_cache


class GDNTransferLM(nn.Module):
    def __init__(self, cfg: GDNTransferConfig):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([GDNTransferBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = _RMSNormLearn(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        nn.init.normal_(self.tok_emb.weight, 0.0, 0.02)

    def param_count(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.tok_emb.weight.numel()
        return {"total_unique": int(total), "emb_tied": int(emb), "non_emb": int(total - emb)}

    def get_optimizer_param_groups(self, weight_decay: float = 0.1) -> List[Dict]:
        decay = [p for _, p in self.named_parameters() if p.requires_grad and p.ndim >= 2]
        nodecay = [p for _, p in self.named_parameters() if p.requires_grad and p.ndim < 2]
        return [{"params": decay, "weight_decay": weight_decay}, {"params": nodecay, "weight_decay": 0.0}]

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        for blk in self.blocks:
            x, _ = blk.forward_seq(x, cache_in=None, return_cache=False)
        return self.final_norm(x)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.forward_hidden(input_ids))

    def prefill_hidden(self, input_ids: torch.Tensor, cache: Optional[Dict] = None) -> Tuple[torch.Tensor, Dict]:
        pos0 = 0 if cache is None else int(cache["pos"])
        x = self.tok_emb(input_ids)
        new_layers = []
        for idx, blk in enumerate(self.blocks):
            lc = None if cache is None else cache["layers"][idx]
            x, nlc = blk.forward_seq(x, cache_in=lc, return_cache=True)
            new_layers.append(nlc)
        return self.final_norm(x), {"pos": pos0 + input_ids.size(1), "layers": new_layers}

    def prefill(self, input_ids: torch.Tensor, cache: Optional[Dict] = None) -> Tuple[torch.Tensor, Dict]:
        h, new_cache = self.prefill_hidden(input_ids, cache=cache)
        return self.lm_head(h), new_cache

    def step(self, next_token: torch.Tensor, cache: Dict) -> Tuple[torch.Tensor, Dict]:
        return self.prefill(next_token, cache=cache)

    @staticmethod
    def cache_bytes(cache: Dict) -> int:
        return sum(t.numel() * t.element_size() for lc in cache["layers"] for t in lc.values())


# Five controlled two-sublayer GDN variants (fixed d_ff per tier)
GDN_VARIANT_SPECS: Dict[str, Dict] = {
    "A": dict(label="A_GDN_Conv_S0",            use_conv=True,  tied_qk=False, tied_init_only=False, key_shift=0, write_first=True),
    "C": dict(label="C_GDN_NoConv_S1_U",        use_conv=False, tied_qk=False, tied_init_only=False, key_shift=1, write_first=False),
    "H": dict(label="H_GDN_NoConv_S1_TiedInit", use_conv=False, tied_qk=False, tied_init_only=True,  key_shift=1, write_first=False),
    "D": dict(label="D_GDN_NoConv_S1_T_Less",   use_conv=False, tied_qk=True,  tied_init_only=False, key_shift=1, write_first=False),
    "I": dict(label="I_GDN_Conv_S1_Tied",       use_conv=True,  tied_qk=True,  tied_init_only=False, key_shift=1, write_first=False),
}

GDN_TIER_BASE_CFG: Dict[str, Dict] = {
    "50m":  dict(vocab_size=50304, d_model=512,  n_layers=8,  delta_n_heads=4, delta_d_k=128, delta_d_v=64, conv_kernel=4, d_ff=1472, triton_chunk_size=32),
    "125m": dict(vocab_size=50304, d_model=768,  n_layers=12, delta_n_heads=6, delta_d_k=128, delta_d_v=64, conv_kernel=4, d_ff=2176, triton_chunk_size=32),
    "350m": dict(vocab_size=50304, d_model=1024, n_layers=24, delta_n_heads=8, delta_d_k=128, delta_d_v=64, conv_kernel=4, d_ff=2880, triton_chunk_size=32),
}


def build_gdn_transfer(
    variant: str,
    tier: str = "50m",
    seed: int = 2026,
    device: str = "cpu",
    use_triton: Optional[bool] = None,
) -> GDNTransferLM:
    """Build one of the five controlled GDN variants (A/C/H/D/I) at 50M, 125M, or 350M.

    For the same seed and tier, variants C and H share identical initial tensors on every parameter
    outside `w_dk`; H copies `W_k(0) := W_q(0)` at step 0 while keeping `w_dk` an independent parameter.
    """
    tier = tier.lower()
    spec = GDN_VARIANT_SPECS[variant]
    base = GDN_TIER_BASE_CFG[tier]
    torch.manual_seed(seed)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cfg = GDNTransferConfig(
        **base,
        use_conv=spec["use_conv"],
        tied_qk=spec["tied_qk"],
        key_shift=spec["key_shift"],
        write_first=spec["write_first"],
        use_triton=(device.startswith("cuda") if use_triton is None else bool(use_triton)),
        triton_tf32=True,
    )
    model = GDNTransferLM(cfg)
    if spec["tied_init_only"]:
        with torch.no_grad():
            for blk in model.blocks:
                assert blk.w_dk is not None and (blk.w_dk.weight is not blk.w_dq.weight)
                blk.w_dk.weight.copy_(blk.w_dq.weight)
    return model.to(device)


@torch.no_grad()
def measure_qk_cosine_layers(model: GDNTransferLM) -> List[float]:
    """Return layer-wise cosine similarity between flattened Q and K projection weights."""
    vals: List[float] = []
    for blk in model.blocks:
        if blk.w_dk is None:
            vals.append(1.0)
        else:
            q = blk.w_dq.weight.float().reshape(-1)
            k = blk.w_dk.weight.float().reshape(-1)
            vals.append(round(float(F.cosine_similarity(q, k, dim=0).item()), 4))
    return vals
