"""Phase 4:自作 Attention / RoPE / Norm の正しさ。"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from myllm.model.config import ModelConfig
from myllm.model.torch_ref.attention import (
    CausalSelfAttention,
    causal_mask,
    scaled_dot_product_attention,
    single_head_attention,
)
from myllm.model.torch_ref.norm import LayerNorm, RMSNorm
from myllm.model.torch_ref.rope import apply_rope, precompute_rope

torch.manual_seed(0)


def test_single_head_matches_torch_sdpa() -> None:
    q, k, v = (torch.randn(7, 16, dtype=torch.float64) for _ in range(3))
    out, w = single_head_attention(q, k, v, causal=True)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.testing.assert_close(out, ref, atol=1e-12, rtol=1e-12)
    assert torch.allclose(w.sum(-1), torch.ones(7, dtype=torch.float64))
    assert torch.equal(w.triu(1), torch.zeros_like(w))  # 未来への重みは 0


@pytest.mark.parametrize("n_kv", [8, 4, 1])  # MHA / GQA / MQA
def test_multi_head_gqa_matches_torch_sdpa(n_kv: int) -> None:
    b, h, t, hd = 2, 8, 11, 16
    q = torch.randn(b, h, t, hd, dtype=torch.float64)
    k = torch.randn(b, n_kv, t, hd, dtype=torch.float64)
    v = torch.randn(b, n_kv, t, hd, dtype=torch.float64)
    out, _ = scaled_dot_product_attention(q, k, v, causal=True)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(n_kv != h))
    torch.testing.assert_close(out, ref, atol=1e-12, rtol=1e-12)


def test_causal_mask_prevents_future_leak() -> None:
    """未来のトークンを書き換えても、それより前の位置の出力は変わらない。"""
    cfg = ModelConfig.llama_style(
        vocab_size=100, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2, max_seq_len=16
    )
    attn = CausalSelfAttention(cfg).double()
    x = torch.randn(1, 10, 32, dtype=torch.float64)
    x2 = x.clone()
    x2[:, 7:] = torch.randn(1, 3, 32, dtype=torch.float64)  # 位置 7 以降を変える
    y, y2 = attn(x), attn(x2)
    torch.testing.assert_close(y[:, :7], y2[:, :7], atol=1e-12, rtol=1e-12)
    assert not torch.allclose(y[:, 7:], y2[:, 7:])
    assert causal_mask(3).tolist() == [
        [True, False, False],
        [True, True, False],
        [True, True, True],
    ]


def test_rope_inner_product_depends_only_on_relative_position() -> None:
    """(R_m q)·(R_n k) が m − n だけで決まる。m, n を同じだけずらしても内積が変わらない。"""
    hd = 16
    cos, sin = precompute_rope(hd, 64)
    q = torch.randn(1, 1, 1, hd)
    k = torch.randn(1, 1, 1, hd)

    def dot(m: int, n: int) -> float:
        qm = apply_rope(q, cos, sin, start_pos=m)
        kn = apply_rope(k, cos, sin, start_pos=n)
        return (qm * kn).sum().item()

    assert dot(5, 2) == pytest.approx(dot(20, 17), abs=1e-5)
    assert dot(5, 2) == pytest.approx(dot(40, 37), abs=1e-5)
    assert dot(5, 2) != pytest.approx(dot(5, 3), abs=1e-3)  # 相対位置が違えば変わる


def test_rope_preserves_norm() -> None:
    cos, sin = precompute_rope(32, 128)
    x = torch.randn(2, 4, 128, 32)
    y = apply_rope(x, cos, sin)
    torch.testing.assert_close(
        x.norm(dim=-1), y.norm(dim=-1), atol=1e-5, rtol=1e-5
    )  # 回転は長さを変えない
    torch.testing.assert_close(y[..., 0, :], x[..., 0, :])  # 位置 0 は角度 0 なので無変化


def test_norms_match_torch() -> None:
    x = torch.randn(3, 5, 64, dtype=torch.float64) * 3 + 1
    ln = LayerNorm(64, eps=1e-5).double()
    ref = F.layer_norm(x, (64,), ln.weight, ln.bias, eps=1e-5)
    torch.testing.assert_close(ln(x), ref, atol=1e-12, rtol=1e-12)

    rms = RMSNorm(64, eps=1e-5).double()
    ref_rms = F.rms_norm(x, (64,), rms.weight, eps=1e-5)
    torch.testing.assert_close(rms(x), ref_rms, atol=1e-12, rtol=1e-12)
    # RMSNorm 後の二乗平均は(weight = 1 なら)1 になる
    assert rms(x).pow(2).mean(-1).allclose(torch.ones(3, 5, dtype=torch.float64), atol=1e-6)


def test_attention_scale_is_sqrt_head_dim() -> None:
    """スケーリングを外すと、次元が大きいほど softmax が飽和する(重みがほぼ one-hot になる)ことの確認。"""
    hd = 256
    q, k = torch.randn(1, 64, hd), torch.randn(1, 64, hd)
    scaled = (q @ k.transpose(-2, -1) / math.sqrt(hd)).softmax(-1)
    unscaled = (q @ k.transpose(-2, -1)).softmax(-1)
    assert scaled.max(-1).values.mean() < 0.2  # 分散している
    assert unscaled.max(-1).values.mean() > 0.9  # 飽和している
