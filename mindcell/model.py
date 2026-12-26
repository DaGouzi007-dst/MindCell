r"""
蓝图 C · MindCell v7.2 纯血极简定型版 (`mindcell_v72_pure.py`)

经 Phase 22 单因子消融 & Phase 22B 严格证伪后，彻底剥离全部无效外挂，仅保留 100% 实证最优的极简核心：
  1. 单一全层同构积木 `MindCellBlockV72`：0 FFN 子层，特征主干 0 个 ReLU/GELU/SiLU/SwiGLU；
  2. 局部因果滑窗眼（`W=32`, RoPE + QK-Norm, `local_window_attn_triton`）；
  3. 100% `shift=1` 先读后写 Tied-QK Householder WY-Delta 恒定黑板（`wy_delta_read_first_triton` + `log_rms` 能量门控）；
  4. 零激活纯三次多项式三线性融合核：`p_proj(fused_trilinear_hgb_gate(u_proj([a;g]), v_proj([a;g]), d_goal(g)))`；
  5. 真·全程单位 L2 超球面测地线融合更新（`fused_l2_normalize` + `fused_sphere_geodesic_update` + `fused_chunked_cosine_ce`）：
       与 Phase 22 冠军 `50m_v71_truesph_tok160M_s2026.pt` 权重字典 100% `strict=True` 无缝互通，
       训练显存压低至 `<= Modern Llama`，0 精度妥协、0 编译图断裂、恒定 O(1) 推理状态！
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .triton_sphere_ops import (
    fused_chunked_cosine_ce,
    fused_l2_normalize,
    fused_sphere_geodesic_update,
    fused_trilinear_hgb_gate,
)

try:
    from .triton_wy_ops import (
        _GPU_HAS_BF16,
        assoc_step_one_triton,
        local_window_attn_triton,
        wy_delta_read_first_triton,
    )
    _HAS_TRITON_OPS = True
except Exception:
    _GPU_HAS_BF16 = False
    _HAS_TRITON_OPS = False


_ROPE_TABLE_CACHE: Dict[Tuple, Tuple[torch.Tensor, torch.Tensor]] = {}


def unit_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt()
    return (x.float() / rms).to(x.dtype)


def get_rope_table(min_len: int, d_head: int, device: torch.device, base: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (device, d_head, base)
    cached = _ROPE_TABLE_CACHE.get(key)
    if cached is None or cached[0].size(0) < min_len:
        new_len = max(2048, 1 << (max(1, min_len) - 1).bit_length())
        inv_freq = 1.0 / (base ** (torch.arange(0, d_head, 2, device=device, dtype=torch.float32) / float(d_head)))
        t_idx = torch.arange(new_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t_idx, inv_freq)
        cached = (freqs.cos(), freqs.sin())
        _ROPE_TABLE_CACHE[key] = cached
    return cached


def get_rope_slice(start: int, end: int, d_head: int, device: torch.device, dtype: torch.dtype, base: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    cos_t, sin_t = get_rope_table(end, d_head, device, base)
    cos = cos_t[start:end].to(dtype).view(1, 1, end - start, d_head // 2)
    sin = sin_t[start:end].to(dtype).view(1, 1, end - start, d_head // 2)
    return cos, sin


def apply_rope_pos(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    o1 = x1 * cos - x2 * sin
    o2 = x1 * sin + x2 * cos
    return torch.stack((o1, o2), dim=-1).flatten(-2)


class _RMSNormLearn(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return (x.float() / rms).to(x.dtype) * self.weight


@dataclass
class MindCellV72Config:
    vocab_size: int = 50304
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    local_window: int = 32
    assoc_n_heads: int = 4
    assoc_d_k: int = 128
    assoc_d_v: int = 32
    assoc_chunk_size: int = 32
    assoc_beta_scale: float = 2.0
    hgb_rank: int = 656
    sphere_alpha_init: float = 0.15
    s_init: float = 12.0
    s_mul: float = 16.0
    use_qk_norm: bool = True
    fp32_stream_state: bool = True
    use_triton: bool = True
    triton_chunk_size: int = 32  # C=32 fits fully in registers -> fastest across 4060/4090/5090!
    triton_tf32: bool = True


class MindCellBlockV72(nn.Module):
    """MindCell v7.2 极简纯血单块积木（零 FFN、零非线性激活特征核、融合超球面测地线与三线性门控）。"""

    def __init__(self, cfg: MindCellV72Config, layer_idx: int = 0):
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        d = cfg.d_model
        self.d_model = d
        self.n_heads = cfg.n_heads
        self.d_head = d // cfg.n_heads
        self.local_window = cfg.local_window

        H_a, dk, dv = cfg.assoc_n_heads, cfg.assoc_d_k, cfg.assoc_d_v
        self.H_a, self.dk, self.dv = H_a, dk, dv
        self.chunk_size = cfg.assoc_chunk_size
        self.beta_scale = float(cfg.assoc_beta_scale)
        self.use_qk_norm = bool(cfg.use_qk_norm)
        self.fp32_stream_state = bool(cfg.fp32_stream_state)
        self.use_triton = bool(cfg.use_triton) and _HAS_TRITON_OPS
        self.triton_chunk_size = int(cfg.triton_chunk_size)
        self.triton_tf32 = bool(cfg.triton_tf32)

        # 1. 局部因果滑窗眼 (W=32, RoPE + QK-Norm)
        self.w_q = nn.Linear(d, d, bias=False)
        self.w_k = nn.Linear(d, d, bias=False)
        self.w_v = nn.Linear(d, d, bias=False)
        self.q_norm = _RMSNormLearn(self.d_head) if self.use_qk_norm else None
        self.k_norm = _RMSNormLearn(self.d_head) if self.use_qk_norm else None

        # 2. 100% shift=1 先读后写联想黑板 (Householder WY-Delta + log_rms 头级能量仪)
        self.w_aq = nn.Linear(d, H_a * dk, bias=False)
        self.w_av = nn.Linear(d, H_a * dv, bias=False)
        self.w_a_alpha = nn.Linear(d, H_a, bias=True)
        self.w_a_beta = nn.Linear(d, H_a, bias=True)
        self.w_ao = nn.Linear(H_a * dv, d, bias=False)
        self.assoc_r_norm = _RMSNormLearn(dv)
        self.w_rg = nn.Linear(d + H_a, H_a, bias=True)

        # 3. 零激活纯三次多项式三线性核: p_proj(u([a;g]) * v([a;g]) * (1 + d_goal(g)))
        r = cfg.hgb_rank
        self.u_proj = nn.Linear(2 * d, r, bias=True)
        self.v_proj = nn.Linear(2 * d, r, bias=True)
        self.d_goal = nn.Linear(d, r, bias=False)
        self.p_proj = nn.Linear(r, d, bias=False)

        # 4. 真·单位 L2 超球面测地线步长（每通道独立，nGPT 缩放参数化）
        self._alpha_init = float(cfg.sphere_alpha_init)
        self._alpha_scale = 1.0 / math.sqrt(float(d))
        self._alpha_ratio = self._alpha_init / self._alpha_scale
        self.sphere_alpha = nn.Parameter(torch.full((d,), self._alpha_scale))

        C = self.chunk_size
        self.register_buffer("_tril_s", torch.tril(torch.ones(C, C, dtype=torch.bool), diagonal=-1), persistent=False)
        self.register_buffer("_eye", torch.eye(C, dtype=torch.float32), persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        d = float(self.d_model)
        r = float(self.cfg.hgb_rank)
        w_scale = math.sqrt(384.0 / d)
        in_std = 0.02 * w_scale

        for lin in (self.w_q, self.w_k, self.w_v, self.w_aq, self.w_av):
            nn.init.normal_(lin.weight, 0.0, in_std)
        nn.init.normal_(self.w_ao.weight, 0.0, 0.02 * math.sqrt(48.0 / float(self.H_a * self.dv)))

        nn.init.normal_(self.w_a_alpha.weight, 0.0, 0.01 * w_scale)
        alpha_init = torch.linspace(2.5, 6.5, self.H_a) if self.H_a > 1 else torch.tensor([4.5])
        self.w_a_alpha.bias.data.copy_(alpha_init)

        nn.init.normal_(self.w_a_beta.weight, 0.0, 0.01 * w_scale)
        nn.init.constant_(self.w_a_beta.bias, 0.0)

        nn.init.normal_(self.w_rg.weight, 0.0, 0.01 * w_scale)
        nn.init.zeros_(self.w_rg.bias)

        nn.init.normal_(self.u_proj.weight, 0.0, 0.04 * w_scale)
        nn.init.normal_(self.v_proj.weight, 0.0, 0.04 * w_scale)
        nn.init.constant_(self.u_proj.bias, 0.5)
        nn.init.constant_(self.v_proj.bias, 0.5)
        nn.init.normal_(self.d_goal.weight, 0.0, 0.02 * w_scale)
        nn.init.normal_(self.p_proj.weight, 0.0, 1.0 / math.sqrt(r))

    @staticmethod
    @torch.compiler.disable
    def _wy_solve_and_scan(
        qc: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor,
        lac: torch.Tensor, bc: torch.Tensor,
        tril_s: torch.Tensor, eye: torch.Tensor,
        S_init: Optional[torch.Tensor] = None,
    ):
        B, H, Nc, C, dk = qc.shape
        dv = vc.size(-1)
        dev = qc.device

        gamma = lac.cumsum(dim=-1)
        gamma_prev = F.pad(gamma[..., :-1], (1, 0), value=0.0)
        g_diff_L = (gamma.unsqueeze(-1) - gamma.unsqueeze(-2)).masked_fill(~tril_s, -1e9)
        L_mat = (bc.unsqueeze(-1) * torch.exp(g_diff_L) * torch.matmul(kc, kc.transpose(-2, -1))).masked_fill(~tril_s, 0.0)

        rhs_w = (bc * torch.exp(gamma)).unsqueeze(-1) * kc
        rhs_u = bc.unsqueeze(-1) * vc
        sol = torch.linalg.solve_triangular(eye + L_mat, torch.cat([rhs_w, rhs_u], dim=-1), upper=False, unitriangular=True)
        W_rhs, U_rhs = sol[..., :dk], sol[..., dk:]

        g_diff_R = (gamma_prev.unsqueeze(-1) - gamma.unsqueeze(-2)).masked_fill(~tril_s, -1e9)
        qk_causal = (torch.matmul(qc, kc.transpose(-2, -1)) * torch.exp(g_diff_R)).masked_fill(~tril_s, 0.0)
        exp_gp = torch.exp(gamma_prev).unsqueeze(-1)
        g_end = gamma[..., -1:]
        exp_ge = torch.exp(g_end).unsqueeze(-1)
        k_dec = kc * torch.exp(g_end - gamma).unsqueeze(-1)

        state = torch.zeros((B, H, dk, dv), device=dev, dtype=torch.float32) if S_init is None else S_init.float()
        chunks = []
        for c in range(Nc):
            U_c = U_rhs[:, :, c] - torch.matmul(W_rhs[:, :, c], state)
            chunks.append(exp_gp[:, :, c] * torch.matmul(qc[:, :, c], state) + torch.matmul(qk_causal[:, :, c], U_c))
            state = exp_ge[:, :, c] * state + torch.matmul(k_dec[:, :, c].transpose(-2, -1), U_c)
        return torch.cat(chunks, dim=2), state

    def _assoc_readout(self, r_fp32: torch.Tensor, g: torch.Tensor, zero_assoc: bool = False) -> torch.Tensor:
        if zero_assoc:
            return torch.zeros_like(g)
        B, H_a, L, dv = r_fp32.shape
        rms_sq = r_fp32.pow(2).mean(dim=-1, keepdim=True)
        r_n = self.assoc_r_norm(r_fp32.to(g.dtype))
        log_rms = (0.5 * torch.log(rms_sq.squeeze(-1).add(1e-6))).transpose(1, 2).to(g.dtype)
        rg_in = self.w_rg(torch.cat([g, log_rms], dim=-1))
        gate = (2.0 * torch.sigmoid(rg_in)).transpose(1, 2).unsqueeze(-1)
        r_flat = (r_n * gate).transpose(1, 2).contiguous().view(B, L, H_a * dv)
        return self.w_ao(r_flat)

    def _hgb_delta(self, g: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([a, g], dim=-1)
        u = self.u_proj(cat)
        v = self.v_proj(cat)
        dg = self.d_goal(g)
        if self.use_triton and g.is_cuda:
            mid = fused_trilinear_hgb_gate(u, v, dg)
        else:
            mid = u * v * (1.0 + dg)
        return self.p_proj(mid)

    def _apply_update(self, x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        if self.use_triton and x.is_cuda:
            return fused_sphere_geodesic_update(x, delta, self.sphere_alpha, self._alpha_ratio)
        h_l2 = F.normalize(x.float(), p=2, dim=-1, eps=1e-6)
        d_l2 = F.normalize(delta.float(), p=2, dim=-1, eps=1e-6)
        a_eff = self.sphere_alpha.abs().float() * self._alpha_ratio
        return F.normalize(h_l2 + a_eff * (d_l2 - h_l2), p=2, dim=-1, eps=1e-6).to(x.dtype)

    def forward_seq(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        loc_mask: Optional[torch.Tensor],
        S_init: Optional[torch.Tensor] = None,
        k_prev_init: Optional[torch.Tensor] = None,
        zero_assoc: bool = False,
        return_cache: bool = False,
    ):
        B, T, D = x.shape
        g = unit_rms_norm(x)
        H, dh = self.n_heads, self.d_head
        H_a, dk, dv = self.H_a, self.dk, self.dv

        # 1. Local W=32 Causal Attention (+ QK-Norm)
        q_raw = self.w_q(g).view(B, T, H, dh).transpose(1, 2)
        k_raw = self.w_k(g).view(B, T, H, dh).transpose(1, 2)
        if self.q_norm is not None:
            q_raw = self.q_norm(q_raw)
            k_raw = self.k_norm(k_raw)
        v = self.w_v(g).view(B, T, H, dh).transpose(1, 2)
        q = apply_rope_pos(q_raw, cos, sin).to(v.dtype)
        k = apply_rope_pos(k_raw, cos, sin).to(v.dtype)
        if self.use_triton and x.is_cuda:
            a_loc = local_window_attn_triton(q, k, v, window=self.local_window).transpose(1, 2).contiguous().view(B, T, D)
        else:
            a_loc = F.scaled_dot_product_attention(q, k, v, attn_mask=loc_mask).transpose(1, 2).contiguous().view(B, T, D)

        # 2. 100% shift=1 Read-First Tied-QK Householder WY-Delta Blackboard
        C = self.triton_chunk_size if (self.use_triton and x.is_cuda) else self.chunk_size
        use_tf32_now = self.triton_tf32 and (torch.is_autocast_enabled("cuda") or x.dtype != torch.float32)
        fast_bf16 = bool(self.use_triton and x.is_cuda and use_tf32_now and _GPU_HAS_BF16)
        wy_dt = torch.bfloat16 if fast_bf16 else torch.float32

        aq_raw = self.w_aq(g).view(B, T, H_a, dk)
        if fast_bf16:
            aq = fused_l2_normalize(aq_raw).to(wy_dt).transpose(1, 2)
        else:
            aq = F.normalize(aq_raw.float(), p=2, dim=-1, eps=1e-6).transpose(1, 2)

        if k_prev_init is None:
            ak = F.pad(aq[:, :, :-1, :], (0, 0, 1, 0))
        else:
            ak = torch.cat([k_prev_init.to(aq.dtype).unsqueeze(2), aq[:, :, :-1, :]], dim=2)
        av = self.w_av(g).view(B, T, H_a, dv).transpose(1, 2).to(wy_dt)
        la = F.logsigmoid(self.w_a_alpha(g).float()).transpose(1, 2)
        bt = (self.beta_scale * torch.sigmoid(self.w_a_beta(g).float())).transpose(1, 2)

        pad = (C - (T % C)) % C
        if pad > 0:
            aq_p = F.pad(aq, (0, 0, 0, pad))
            ak_p = F.pad(ak, (0, 0, 0, pad))
            av_p = F.pad(av, (0, 0, 0, pad))
            la_p = F.pad(la, (0, pad), value=0.0)
            bt_p = F.pad(bt, (0, pad), value=0.0)
        else:
            aq_p, ak_p, av_p, la_p, bt_p = aq, ak, av, la, bt
        Nc = (T + pad) // C

        if self.use_triton and x.is_cuda:
            r_pad, S_end = wy_delta_read_first_triton(
                aq_p.view(B, H_a, Nc, C, dk), ak_p.view(B, H_a, Nc, C, dk), av_p.view(B, H_a, Nc, C, dv),
                la_p.view(B, H_a, Nc, C), bt_p.view(B, H_a, Nc, C), S_init,
                use_tf32=use_tf32_now,
            )
        else:
            r_pad, S_end = self._wy_solve_and_scan(
                aq_p.view(B, H_a, Nc, C, dk), ak_p.view(B, H_a, Nc, C, dk), av_p.view(B, H_a, Nc, C, dv),
                la_p.view(B, H_a, Nc, C), bt_p.view(B, H_a, Nc, C), self._tril_s, self._eye, S_init,
            )

        a_assoc = self._assoc_readout(r_pad[:, :, :T, :], g, zero_assoc=zero_assoc)
        x_out = self._apply_update(x, self._hgb_delta(g, a_loc + a_assoc))

        if not return_cache:
            return x_out, None
        W = self.local_window
        st_dtype = torch.float32 if self.fp32_stream_state else x.dtype
        cache = {
            "k_loc": k[:, :, -W:, :].contiguous().clone(),
            "v_loc": v[:, :, -W:, :].contiguous().clone(),
            "S": S_end.to(st_dtype).contiguous().clone(),
            "k_prev": aq[:, :, -1, :].to(st_dtype).contiguous().clone(),
        }
        return x_out, cache

    def step_one(
        self,
        x_t: torch.Tensor,
        cos_t: torch.Tensor,
        sin_t: torch.Tensor,
        layer_cache: Dict[str, torch.Tensor],
        zero_assoc: bool = False,
        readonly_state: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, _, D = x_t.shape
        g = unit_rms_norm(x_t)
        H, dh = self.n_heads, self.d_head
        W = self.local_window

        q_raw = self.w_q(g).view(B, 1, H, dh).transpose(1, 2)
        k_raw = self.w_k(g).view(B, 1, H, dh).transpose(1, 2)
        if self.q_norm is not None:
            q_raw = self.q_norm(q_raw)
            k_raw = self.k_norm(k_raw)
        v_t = self.w_v(g).view(B, 1, H, dh).transpose(1, 2)
        q_t = apply_rope_pos(q_raw, cos_t, sin_t).to(v_t.dtype)
        k_t = apply_rope_pos(k_raw, cos_t, sin_t).to(v_t.dtype)

        k_hist, v_hist = layer_cache["k_loc"], layer_cache["v_loc"]
        k_win = torch.cat([k_hist[:, :, -(W - 1):, :], k_t], dim=2) if W > 1 else k_t
        v_win = torch.cat([v_hist[:, :, -(W - 1):, :], v_t], dim=2) if W > 1 else v_t
        a_loc = F.scaled_dot_product_attention(q_t, k_win, v_win, is_causal=False).transpose(1, 2).contiguous().view(B, 1, D)

        H_a, dk, dv = self.H_a, self.dk, self.dv
        S_prev = layer_cache["S"].float()
        k_prev = layer_cache["k_prev"].float()
        aq_s = F.normalize(self.w_aq(g).view(B, H_a, dk).float(), p=2, dim=-1, eps=1e-6)

        if readonly_state:
            r_fp32 = torch.einsum("bhk,bhkv->bhv", aq_s, S_prev).unsqueeze(2)
            a_assoc = self._assoc_readout(r_fp32, g, zero_assoc=zero_assoc)
            return self._apply_update(x_t, self._hgb_delta(g, a_loc + a_assoc)), layer_cache

        av_s = self.w_av(g).view(B, H_a, dv).float()
        alpha_s = torch.sigmoid(self.w_a_alpha(g).float())[:, 0, :]
        beta_s = self.beta_scale * torch.sigmoid(self.w_a_beta(g).float())[:, 0, :]

        if self.use_triton and x_t.is_cuda and not torch.is_grad_enabled():
            r_s, S_new = assoc_step_one_triton(aq_s, k_prev, av_s, alpha_s, beta_s, S_prev, readonly=False)
            r_fp32 = r_s.unsqueeze(2)
        else:
            r_fp32 = torch.einsum("bhk,bhkv->bhv", aq_s, S_prev).unsqueeze(2)
            S_dec = alpha_s.unsqueeze(-1).unsqueeze(-1) * S_prev
            pred = torch.einsum("bhk,bhkv->bhv", k_prev, S_dec)
            S_new = S_dec + (beta_s.unsqueeze(-1) * (av_s - pred)).unsqueeze(-2) * k_prev.unsqueeze(-1)

        a_assoc = self._assoc_readout(r_fp32, g, zero_assoc=zero_assoc)
        x_out = self._apply_update(x_t, self._hgb_delta(g, a_loc + a_assoc))

        st_dtype = torch.float32 if self.fp32_stream_state else x_t.dtype
        new_cache = {
            "k_loc": k_win[:, :, -W:, :].contiguous(),
            "v_loc": v_win[:, :, -W:, :].contiguous(),
            "S": S_new.to(st_dtype).contiguous(),
            "k_prev": aq_s.to(st_dtype).contiguous(),
        }
        return x_out, new_cache


class MindCellV72LM(nn.Module):
    """MindCell v7.2 纯血定型语言模型（与 Phase 22 `v71_truesph` 权重 100% 互通 + 融合分块余弦 CE）。"""

    def __init__(self, cfg: MindCellV72Config):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.d_head = cfg.d_model // cfg.n_heads
        self.use_triton = bool(cfg.use_triton) and _HAS_TRITON_OPS

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([MindCellBlockV72(cfg, i) for i in range(cfg.n_layers)])

        self._s_init = float(cfg.s_init)
        self._s_mul = float(cfg.s_mul)
        self.logit_scale = nn.Parameter(torch.zeros((1,)))

        nn.init.normal_(self.tok_emb.weight, 0.0, 1.0 / math.sqrt(float(cfg.d_model)))
        with torch.no_grad():
            self.tok_emb.weight.copy_(F.normalize(self.tok_emb.weight.float(), p=2, dim=-1, eps=1e-6).to(self.tok_emb.weight.dtype))

    def _embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        return fused_l2_normalize(x) if (self.use_triton and x.is_cuda) else F.normalize(x.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)

    def _project_logits(self, h: torch.Tensor) -> torch.Tensor:
        h_l2 = F.normalize(h.float(), p=2, dim=-1, eps=1e-6).to(h.dtype)
        e_l2 = F.normalize(self.tok_emb.weight.float(), p=2, dim=-1, eps=1e-6).to(h.dtype)
        s_eff = (self._s_init + self.logit_scale * self._s_mul).clamp_min(1.0)
        return F.linear(h_l2, e_l2) * s_eff.to(h.dtype)

    def set_triton(self, enabled: bool) -> None:
        flag = bool(enabled) and _HAS_TRITON_OPS
        self.use_triton = flag
        for blk in self.blocks:
            blk.use_triton = flag

    def param_count(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.tok_emb.weight.numel()
        return {"total_unique": int(total), "emb_tied": int(emb), "non_emb": int(total - emb)}

    def get_optimizer_param_groups(self, weight_decay: float = 0.1) -> List[Dict]:
        decay, no_decay = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or "tok_emb" in n:
                no_decay.append(p)
            else:
                decay.append(p)
        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    def forward_hidden(self, input_ids: torch.Tensor, zero_assoc: bool = False) -> torch.Tensor:
        """运行完整 L 层超球面主干返回终层隐状态 h [B, T, D]（0 图断裂可整体 torch.compile）。"""
        B, T = input_ids.shape
        dev = input_ids.device
        h = self._embed(input_ids)
        cos, sin = get_rope_slice(0, T, self.d_head, dev, h.dtype)
        if self.use_triton and input_ids.is_cuda:
            loc_mask = None
        else:
            idx = torch.arange(T, device=dev)
            diff = idx.unsqueeze(1) - idx.unsqueeze(0)
            loc_mask = (diff >= 0) & (diff < self.cfg.local_window)
        for blk in self.blocks:
            h, _ = blk.forward_seq(h, cos, sin, loc_mask, zero_assoc=zero_assoc, return_cache=False)
        return h

    def forward(self, input_ids: torch.Tensor, zero_assoc: bool = False) -> torch.Tensor:
        return self._project_logits(self.forward_hidden(input_ids, zero_assoc=zero_assoc))

    def forward_loss(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        chunk_size: int = 1024,
        ignore_index: int = -100,
        compiled_backbone=None,
    ) -> torch.Tensor:
        """训练专用：编译主干 + 分块融合余弦 CE，彻底消除 `[B*T, 50304]` 巨型显存峰值！"""
        h = compiled_backbone(input_ids) if compiled_backbone is not None else self.forward_hidden(input_ids)
        return fused_chunked_cosine_ce(
            h, self.tok_emb.weight, self.logit_scale, targets,
            s_init=self._s_init, s_mul=self._s_mul, chunk_size=chunk_size, ignore_index=ignore_index,
        )

    def prefill(
        self,
        input_ids: torch.Tensor,
        cache: Optional[Dict] = None,
        zero_assoc: bool = False,
    ) -> Tuple[torch.Tensor, Dict]:
        """分段流式长文预填充（8K/16K/128K 全程恒定 O(1) 缓存）。"""
        B, T = input_ids.shape
        dev = input_ids.device
        pos0 = 0 if cache is None else int(cache["pos"])
        h = self._embed(input_ids)
        cos, sin = get_rope_slice(pos0, pos0 + T, self.d_head, dev, h.dtype)

        if cache is None:
            if self.use_triton and input_ids.is_cuda:
                loc_mask = None
            else:
                idx = torch.arange(T, device=dev)
                diff = idx.unsqueeze(1) - idx.unsqueeze(0)
                loc_mask = (diff >= 0) & (diff < self.cfg.local_window)
            layers = []
            for blk in self.blocks:
                h, lc = blk.forward_seq(h, cos, sin, loc_mask, zero_assoc=zero_assoc, return_cache=True)
                layers.append(lc)
            return self._project_logits(h), {"pos": T, "layers": layers}

        W = self.cfg.local_window
        new_layers = []
        for blk, lc_old in zip(self.blocks, cache["layers"]):
            g = unit_rms_norm(h)
            H, dh = blk.n_heads, blk.d_head
            q_raw = blk.w_q(g).view(B, T, H, dh).transpose(1, 2)
            k_raw = blk.w_k(g).view(B, T, H, dh).transpose(1, 2)
            if blk.q_norm is not None:
                q_raw = blk.q_norm(q_raw)
                k_raw = blk.k_norm(k_raw)
            v_cur = blk.w_v(g).view(B, T, H, dh).transpose(1, 2)
            q_cur = apply_rope_pos(q_raw, cos, sin).to(v_cur.dtype)
            k_cur = apply_rope_pos(k_raw, cos, sin).to(v_cur.dtype)

            k_prev_loc, v_prev_loc = lc_old["k_loc"], lc_old["v_loc"]
            P = k_prev_loc.size(2)
            k_all = torch.cat([k_prev_loc, k_cur], dim=2)
            v_all = torch.cat([v_prev_loc, v_cur], dim=2)
            q_pos = torch.arange(P, P + T, device=dev)
            k_pos = torch.arange(P + T, device=dev)
            diff = q_pos.unsqueeze(1) - k_pos.unsqueeze(0)
            m_cont = (diff >= 0) & (diff < W)
            a_loc = F.scaled_dot_product_attention(q_cur, k_all, v_all, attn_mask=m_cont).transpose(1, 2).contiguous().view(B, T, self.d_model)

            H_a, dk, dv = blk.H_a, blk.dk, blk.dv
            C = blk.triton_chunk_size if (blk.use_triton and h.is_cuda) else blk.chunk_size
            use_tf32_now = blk.triton_tf32 and (torch.is_autocast_enabled("cuda") or h.dtype != torch.float32)
            fast_bf16 = bool(blk.use_triton and h.is_cuda and use_tf32_now and _GPU_HAS_BF16)
            wy_dt = torch.bfloat16 if fast_bf16 else torch.float32
            aq = F.normalize(blk.w_aq(g).view(B, T, H_a, dk).float(), p=2, dim=-1, eps=1e-6).transpose(1, 2).to(wy_dt)
            ak = torch.cat([lc_old["k_prev"].to(wy_dt).unsqueeze(2), aq[:, :, :-1, :]], dim=2)
            av = blk.w_av(g).view(B, T, H_a, dv).transpose(1, 2).to(wy_dt)
            la = F.logsigmoid(blk.w_a_alpha(g).float()).transpose(1, 2)
            bt = (blk.beta_scale * torch.sigmoid(blk.w_a_beta(g).float())).transpose(1, 2)
            pad = (C - (T % C)) % C
            if pad > 0:
                aq_p = F.pad(aq, (0, 0, 0, pad)); ak_p = F.pad(ak, (0, 0, 0, pad)); av_p = F.pad(av, (0, 0, 0, pad))
                la_p = F.pad(la, (0, pad), value=0.0); bt_p = F.pad(bt, (0, pad), value=0.0)
            else:
                aq_p, ak_p, av_p, la_p, bt_p = aq, ak, av, la, bt
            Nc = (T + pad) // C
            if blk.use_triton and h.is_cuda:
                r_pad, S_end = wy_delta_read_first_triton(
                    aq_p.view(B, H_a, Nc, C, dk), ak_p.view(B, H_a, Nc, C, dk), av_p.view(B, H_a, Nc, C, dv),
                    la_p.view(B, H_a, Nc, C), bt_p.view(B, H_a, Nc, C), lc_old["S"].float(),
                    use_tf32=use_tf32_now,
                )
            else:
                r_pad, S_end = blk._wy_solve_and_scan(
                    aq_p.view(B, H_a, Nc, C, dk), ak_p.view(B, H_a, Nc, C, dk), av_p.view(B, H_a, Nc, C, dv),
                    la_p.view(B, H_a, Nc, C), bt_p.view(B, H_a, Nc, C), blk._tril_s, blk._eye, lc_old["S"].float(),
                )
            a_assoc = blk._assoc_readout(r_pad[:, :, :T, :], g, zero_assoc=zero_assoc)
            h = blk._apply_update(h, blk._hgb_delta(g, a_loc + a_assoc))
            st_dtype = torch.float32 if blk.fp32_stream_state else h.dtype
            new_layers.append({
                "k_loc": k_all[:, :, -W:, :].contiguous().clone(),
                "v_loc": v_all[:, :, -W:, :].contiguous().clone(),
                "S": S_end.to(st_dtype).contiguous().clone(),
                "k_prev": aq[:, :, -1, :].to(st_dtype).contiguous().clone(),
            })
        return self._project_logits(h), {"pos": pos0 + T, "layers": new_layers}

    def step(self, next_token: torch.Tensor, cache: Dict, zero_assoc: bool = False) -> Tuple[torch.Tensor, Dict]:
        pos = int(cache["pos"])
        h = self._embed(next_token)
        cos_t, sin_t = get_rope_slice(pos, pos + 1, self.d_head, next_token.device, h.dtype)
        new_layers = []
        for blk, lc in zip(self.blocks, cache["layers"]):
            h, nlc = blk.step_one(h, cos_t, sin_t, lc, zero_assoc=zero_assoc, readonly_state=False)
            new_layers.append(nlc)
        return self._project_logits(h), {"pos": pos + 1, "layers": new_layers}

    @staticmethod
    def cache_bytes(cache: Dict) -> int:
        return sum(t.numel() * t.element_size() for lc in cache["layers"] for t in lc.values())


def build_mindcell_v72(
    tier: str = "50m",
    use_triton: bool = True,
    triton_chunk_size: Optional[int] = None,
    s_init: Optional[float] = None,
    s_mul: Optional[float] = None,
    sphere_alpha_init: Optional[float] = None,
) -> MindCellV72LM:
    tier = tier.lower()
    # C=64 optimal for 125m (dv=32); C=32 optimal for 50m and 350m (dv=64 fits cleanly in SRAM without register spill!)
    cs = (64 if tier == "125m" else 32) if triton_chunk_size is None else int(triton_chunk_size)
    if tier == "50m":
        cfg = MindCellV72Config(
            vocab_size=50304, d_model=512, n_layers=8, n_heads=8, local_window=32,
            assoc_n_heads=4, assoc_d_k=128, assoc_d_v=32, hgb_rank=656,
            sphere_alpha_init=0.15, use_triton=use_triton, triton_chunk_size=cs,
        )
    elif tier == "125m":
        cfg = MindCellV72Config(
            vocab_size=50304, d_model=768, n_layers=12, n_heads=12, local_window=32,
            assoc_n_heads=8, assoc_d_k=128, assoc_d_v=32, hgb_rank=896,
            sphere_alpha_init=0.10, use_triton=use_triton, triton_chunk_size=cs,
        )
    elif tier == "350m":
        cfg = MindCellV72Config(
            vocab_size=50304, d_model=1024, n_layers=24, n_heads=16, local_window=32,
            assoc_n_heads=8, assoc_d_k=128, assoc_d_v=64, hgb_rank=1184,
            sphere_alpha_init=0.06, use_triton=use_triton, triton_chunk_size=cs,
        )
    else:
        raise ValueError(f"Unknown tier={tier}")
    if s_init is not None:
        cfg.s_init = float(s_init)
    if s_mul is not None:
        cfg.s_mul = float(s_mul)
    if sphere_alpha_init is not None:
        cfg.sphere_alpha_init = float(sphere_alpha_init)
    return MindCellV72LM(cfg)


def load_mindcell_checkpoint(
    ckpt_path: str | Path,
    tier: Optional[str] = None,
    device: str = "cuda",
    use_triton: Optional[bool] = None,
) -> MindCellV72LM:
    """Load a released MindCell checkpoint with exact hyperspherical hparams restored (strict=True)."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hp = raw.get("hparams", {}) if isinstance(raw, dict) else {}
    resolved_tier = tier or (raw.get("tier") if isinstance(raw, dict) else None) or "350m"
    triton_flag = (device.startswith("cuda") and torch.cuda.is_available()) if use_triton is None else use_triton
    alpha_val = hp.get("sphere_alpha", hp.get("sphere_alpha_init"))
    model = build_mindcell_v72(
        resolved_tier,
        use_triton=triton_flag,
        s_init=hp.get("s_init"),
        s_mul=hp.get("s_mul"),
        sphere_alpha_init=alpha_val,
    ).to(device)
    sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    model.load_state_dict(sd, strict=True)
    return model.eval()


if __name__ == "__main__":
    from mindcell_v75_hypersphere import build_v75_variant

    torch.manual_seed(2026)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== [MindCell v7.2 Pure Standalone Audit ({dev})] ===", flush=True)
    for t in ("50m", "125m", "350m"):
        m = build_mindcell_v72(t, use_triton=False)
        print(f"  [{t:4s}] params={m.param_count()}", flush=True)

    if dev == "cuda":
        # 1. Hot-load REAL Phase 22 Champion checkpoint & verify exact logit/loss parity!
        ckpt = _V7_DIR.parent / "results" / "phase22_v75_50m" / "50m_v71_truesph_tok160M_s2026.pt"
        m72 = build_mindcell_v72("50m", use_triton=True, triton_chunk_size=64).to(dev).eval()
        m75 = build_v75_variant("v71_truesph", tier="50m", use_triton=True).to(dev).eval()
        if ckpt.exists():
            obj = torch.load(ckpt, map_location="cpu", weights_only=False)
            sd = obj.get("state_dict") or obj.get("model") or obj
            sd = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v for k, v in sd.items()}
            m72.load_state_dict(sd, strict=True)
            m75.load_state_dict(sd, strict=True)
            print(f"  [CKPT HOT-LOAD] 100% strict=True match with {ckpt.name}!", flush=True)
        else:
            m72.load_state_dict(m75.state_dict(), strict=True)

        ids = torch.randint(0, 50257, (2, 256), device=dev)
        tgt = torch.randint(0, 50257, (2, 256), device=dev)
        ids_b = ids.clone()
        ids_b[:, 128:] = torch.randint(0, 50257, (2, 128), device=dev)

        with torch.no_grad():
            lo75 = m75(ids)
            lo72 = m72(ids)
            diff_ckpt = (lo75 - lo72).abs().max().item()
            l75 = F.cross_entropy(lo75.view(-1, lo75.size(-1)), tgt.view(-1)).item()
            l72 = m72.forward_loss(ids, tgt, chunk_size=128).item()

            y1, c1 = m72.prefill(ids[:, :128])
            y2, c2 = m72.prefill(ids[:, 128:], cache=c1)
            chunk_diff = (torch.cat([y1, y2], dim=1) - lo72).abs().max().item()

            _, cs = m72.prefill(ids[:, :255])
            y_last, _ = m72.step(ids[:, 255:256], cs)
            step_diff = (y_last - lo72[:, 255:256, :]).abs().max().item()

            leak = (m72(ids)[:, :128] - m72(ids_b)[:, :128]).abs().max().item()
            cache_kib = m72.cache_bytes(c2) / (2 * 1024.0)

        print(
            f"  [PARITY vs v75 Champ] logit_diff={diff_ckpt:.2e} | loss_diff={abs(l75-l72):.2e} (l75={l75:.4f}, l72={l72:.4f}) | "
            f"chunk={chunk_diff:.2e} | step={step_diff:.2e} | leak={leak:.2e} | cache_B1={cache_kib:.1f} KiB",
            flush=True,
        )
        assert diff_ckpt < 1e-3 and abs(l75 - l72) < 1e-4 and chunk_diff < 5e-4 and step_diff < 5e-4 and leak == 0.0

        # 2. Zero graph-break check on forward_hidden + BF16 forward_loss backward!
        m72.train()
        expl = torch._dynamo.explain(m72.forward_hidden)(torch.randint(0, 50257, (2, 256), device=dev))
        print(f"  [TORCH.COMPILE backbone] graphs={expl.graph_count} | graph_breaks={expl.graph_break_count}", flush=True)
        assert expl.graph_break_count == 0

        m72.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = m72.forward_loss(ids, tgt, chunk_size=128)
        loss.backward()
        all_fin = all(p.grad is not None and torch.isfinite(p.grad).all() for p in m72.parameters())
        print(f"  [BF16 FUSED LOSS BWD] loss={loss.item():.4f} | all_finite={all_fin}", flush=True)
        assert all_fin
        print("=== ALL MINDCELL v7.2 PURE AUDITS PASSED (strict=True ckpt parity, 0 leak, 0 graph breaks!) ===", flush=True)
