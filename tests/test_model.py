"""Phase 4:MyLLM 本体(PyTorch 参照実装)の形・パラメータ数・学習可能性。"""

from __future__ import annotations

import pytest
import torch

from myllm.model.config import ModelConfig
from myllm.model.torch_ref.model import MyLLM

TINY = dict(vocab_size=300, d_model=64, n_layers=2, n_heads=4, max_seq_len=32)


@pytest.mark.parametrize(
    "cfg",
    [
        ModelConfig.gpt2_style(**TINY),
        ModelConfig.llama_style(**TINY, n_kv_heads=2),
        ModelConfig.llama_style(**TINY, n_kv_heads=1, tie_embeddings=False),
        ModelConfig.gpt2_style(**TINY, tie_embeddings=False),
    ],
    ids=["gpt2", "llama-gqa", "llama-mqa-untied", "gpt2-untied"],
)
def test_param_count_matches_config_estimate(cfg: ModelConfig) -> None:
    model = MyLLM(cfg)
    assert model.n_params() == cfg.n_params()


def test_forward_shapes_and_loss() -> None:
    cfg = ModelConfig.llama_style(**TINY, n_kv_heads=2)
    model = MyLLM(cfg)
    ids = torch.randint(0, cfg.vocab_size, (3, 16))
    logits, loss = model(ids)
    assert logits.shape == (3, 16, cfg.vocab_size)
    assert loss is None
    logits, loss = model(ids, targets=torch.roll(ids, -1, dims=1))
    assert loss is not None and loss.ndim == 0
    # 初期状態では一様分布に近いので loss ≈ ln V
    assert abs(loss.item() - torch.log(torch.tensor(float(cfg.vocab_size))).item()) < 0.5


def test_inputs_embeds_interface() -> None:
    cfg = ModelConfig.llama_style(**TINY)
    model = MyLLM(cfg)
    ids = torch.randint(0, cfg.vocab_size, (2, 8))
    logits_a, _ = model(ids)
    logits_b, _ = model(inputs_embeds=model.embed(ids))
    torch.testing.assert_close(logits_a, logits_b)
    with pytest.raises(ValueError):
        model(ids, inputs_embeds=model.embed(ids))
    with pytest.raises(ValueError):
        model(torch.randint(0, cfg.vocab_size, (1, cfg.max_seq_len + 1)))


def test_tied_embeddings_share_storage() -> None:
    model = MyLLM(ModelConfig.llama_style(**TINY))
    assert model.lm_head.weight.data_ptr() == model.tok_emb.weight.data_ptr()


def test_tiny_model_can_overfit_a_sequence() -> None:
    """1 本の系列を丸暗記できる = forward / backward / 初期化が壊れていない。"""
    torch.manual_seed(0)
    cfg = ModelConfig.llama_style(**TINY, n_kv_heads=2)
    model = MyLLM(cfg)
    ids = torch.randint(0, cfg.vocab_size, (1, 24))
    x, y = ids[:, :-1], ids[:, 1:]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(150):
        _, loss = model(x, targets=y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert first is not None and loss.item() < first * 0.2
