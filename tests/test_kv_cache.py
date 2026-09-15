"""Phase 5:KV Cache と高速 attention の正しさ。

- キャッシュを使った逐次生成と、全系列を毎回 forward する生成が同じ logits を出す
- mx.fast.scaled_dot_product_attention が自作版と一致する(GQA 含む)
- 学習位置埋め込み(GPT-2 型)でもキャッシュ時の位置がずれない
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from myllm.inference.generate import generate_tokens
from myllm.inference.kv_cache import make_caches
from myllm.model.config import ModelConfig
from myllm.model.mlx_impl.attention import causal_mask, fast_attention, scaled_dot_product_attention
from myllm.model.mlx_impl.model import MyLLM

TINY = dict(vocab_size=300, d_model=64, n_layers=2, n_heads=4, max_seq_len=64)


@pytest.mark.parametrize(
    "cfg",
    [ModelConfig.llama_style(**TINY, n_kv_heads=2), ModelConfig.gpt2_style(**TINY)],
    ids=["llama-gqa", "gpt2-learned-pos"],
)
def test_cached_decoding_matches_full_forward(cfg: ModelConfig) -> None:
    mx.random.seed(0)
    model = MyLLM(cfg)
    ids = mx.random.randint(0, cfg.vocab_size, (1, 12))
    full = model(ids)  # (1, 12, V)

    caches = make_caches(cfg.n_layers)
    # prefill 8 トークン、その後 1 トークンずつ 4 回
    out_prefill = model(ids[:, :8], caches=caches)
    steps = [model(ids[:, i : i + 1], caches=caches) for i in range(8, 12)]
    incremental = mx.concatenate([out_prefill, *steps], axis=1)
    mx.eval(full, incremental)
    np.testing.assert_allclose(np.array(incremental), np.array(full), atol=1e-4, rtol=1e-4)
    assert caches[0].offset == 12


def test_causal_mask_with_offset() -> None:
    m = np.array(causal_mask(2, 5))  # 2 クエリ、5 キー:過去 3 トークンは全部見える
    assert np.isfinite(m[0, :4]).all() and np.isinf(m[0, 4])
    assert np.isfinite(m[1]).all()


@pytest.mark.parametrize("n_kv", [4, 2, 1])
def test_fast_attention_matches_manual(n_kv: int) -> None:
    mx.random.seed(1)
    b, h, tq, tk, hd = 2, 4, 5, 9, 16
    q = mx.random.normal((b, h, tq, hd))
    k = mx.random.normal((b, n_kv, tk, hd))
    v = mx.random.normal((b, n_kv, tk, hd))
    manual, _ = scaled_dot_product_attention(q, k, v)
    fast = fast_attention(q, k, v)
    mx.eval(manual, fast)
    np.testing.assert_allclose(np.array(fast), np.array(manual), atol=1e-5, rtol=1e-5)


def test_fast_attention_model_matches_slow_model() -> None:
    mx.random.seed(2)
    slow_cfg = ModelConfig.llama_style(**TINY, n_kv_heads=2)
    fast_cfg = ModelConfig.llama_style(**TINY, n_kv_heads=2, fast_attention=True)
    slow, fast = MyLLM(slow_cfg), MyLLM(fast_cfg)
    fast.update(slow.parameters())
    ids = mx.random.randint(0, 300, (2, 20))
    a, b = slow(ids), fast(ids)
    mx.eval(a, b)
    np.testing.assert_allclose(np.array(b), np.array(a), atol=1e-4, rtol=1e-4)
    # bf16 でも動く
    fast.set_dtype(mx.bfloat16)
    out = fast(ids)
    mx.eval(out)
    assert out.dtype == mx.bfloat16


def test_generate_with_and_without_cache_agree_greedy() -> None:
    mx.random.seed(3)
    cfg = ModelConfig.llama_style(**TINY, n_kv_heads=2)
    model = MyLLM(cfg)
    prompt = [1, 2, 3, 4]
    with_cache = list(generate_tokens(model, prompt, 10, temperature=0.0, use_cache=True))
    without = list(generate_tokens(model, prompt, 10, temperature=0.0, use_cache=False))
    assert with_cache == without
    assert len(with_cache) == 10
    # stop_ids:最初のトークンを停止トークンにすると何も yield されずに止まる
    assert list(generate_tokens(model, prompt, 10, temperature=0.0, stop_ids={with_cache[0]})) == []
    # 出てこないトークンを停止トークンにしても長さは変わらない
    never = next(t for t in range(cfg.vocab_size - 1, -1, -1) if t not in with_cache)
    assert len(list(generate_tokens(model, prompt, 10, temperature=0.0, stop_ids={never}))) == 10


def test_generate_batch_matches_single_sequence() -> None:
    """バッチ生成が 1 本ずつの生成と一致する(greedy なら決定的)。"""
    import mlx.core as mx

    from myllm.inference.generate import generate_batch, generate_tokens
    from myllm.model.config import ModelConfig
    from myllm.model.mlx_impl.model import MyLLM

    mx.random.seed(0)
    model = MyLLM(
        ModelConfig.llama_style(vocab_size=50, d_model=32, n_layers=2, n_heads=4, max_seq_len=64)
    )
    prompt = [1, 2, 3, 4]
    single = list(generate_tokens(model, prompt, 12, temperature=0.0))
    batch = generate_batch(model, prompt, n_samples=3, max_new_tokens=12, temperature=0.0)
    assert len(batch) == 3
    for seq in batch:
        assert seq == single  # greedy なので全サンプルが同一で、1 本生成とも一致

    # 停止トークンを出した系列はそこで確定する(停止トークン自体は出力に含めない)
    stop = single[3]
    cut = single.index(stop)  # 同じトークンが前にも出ていることがあるので最初の出現で切れる
    stopped = generate_batch(
        model, prompt, n_samples=2, max_new_tokens=12, temperature=0.0, stop_ids={stop}
    )
    assert all(s == single[:cut] for s in stopped)

    # temperature > 0 ならサンプルが分かれる(多様性が出ないと GRPO の意味がない)
    mx.random.seed(1)
    varied = generate_batch(model, prompt, n_samples=8, max_new_tokens=12, temperature=1.5)
    assert len({tuple(s) for s in varied}) > 1

    with pytest.raises(ValueError):
        generate_batch(model, [], 2, 4)
    with pytest.raises(ValueError):
        generate_batch(model, prompt, 0, 4)
