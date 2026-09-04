"""Phase 2:自作 softmax / log_softmax / cross_entropy とサンプリングの正しさ。"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from myllm.inference.sampling import greedy, sample_with_temperature, top_k
from myllm.tokenizer.char import CharVocab
from myllm.training.losses import bits_per_token, cross_entropy, log_softmax, softmax


@pytest.fixture
def logits() -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    return torch.randn(8, 50, generator=g, dtype=torch.float64) * 3.0


def test_softmax_matches_torch(logits: torch.Tensor) -> None:
    torch.testing.assert_close(softmax(logits), F.softmax(logits, dim=-1), atol=1e-12, rtol=1e-12)
    assert torch.allclose(softmax(logits).sum(-1), torch.ones(8, dtype=torch.float64))


def test_log_softmax_matches_torch(logits: torch.Tensor) -> None:
    torch.testing.assert_close(
        log_softmax(logits), F.log_softmax(logits, dim=-1), atol=1e-12, rtol=1e-12
    )


def test_softmax_is_stable_for_huge_logits() -> None:
    # 素朴な exp(1000) は inf。最大値シフトで有限のまま計算できる
    huge = torch.tensor([[1000.0, 999.0, 0.0]])
    p = softmax(huge)
    assert torch.isfinite(p).all()
    torch.testing.assert_close(p, F.softmax(huge, dim=-1))
    lp = log_softmax(huge)
    assert torch.isfinite(lp).all()


def test_cross_entropy_matches_torch_value_and_grad(logits: torch.Tensor) -> None:
    targets = torch.arange(8) % 50
    mine_in = logits.clone().requires_grad_(True)
    ref_in = logits.clone().requires_grad_(True)
    mine = cross_entropy(mine_in, targets)
    ref = F.cross_entropy(ref_in, targets)
    torch.testing.assert_close(mine, ref, atol=1e-12, rtol=1e-12)
    mine.backward()
    ref.backward()
    torch.testing.assert_close(mine_in.grad, ref_in.grad, atol=1e-12, rtol=1e-12)


def test_uniform_logits_give_ln_v() -> None:
    v = 65
    logits = torch.zeros(4, v)
    targets = torch.tensor([0, 10, 20, 64])
    assert cross_entropy(logits, targets).item() == pytest.approx(math.log(v), rel=1e-6)
    assert bits_per_token(math.log(2.0)) == pytest.approx(1.0)


def test_greedy_and_temperature_zero() -> None:
    logits = torch.tensor([[0.1, 5.0, -2.0], [3.0, 0.0, 0.0]])
    assert greedy(logits).tolist() == [1, 0]
    assert sample_with_temperature(logits, temperature=0.0).tolist() == [1, 0]


def test_low_temperature_approaches_greedy() -> None:
    g = torch.Generator().manual_seed(0)
    logits = torch.tensor([0.0, 2.0, 1.0]).repeat(2000, 1)
    picks = sample_with_temperature(logits, temperature=0.05, generator=g)
    assert (picks == 1).float().mean().item() > 0.99


def test_top_k_never_picks_outside_k() -> None:
    g = torch.Generator().manual_seed(0)
    logits = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0]).repeat(2000, 1)
    picks = top_k(logits, k=2, temperature=5.0, generator=g)
    assert set(picks.tolist()) <= {3, 4}
    assert top_k(logits[:1], k=1).item() == 4  # k=1 は greedy


def test_char_vocab_roundtrip(tmp_path) -> None:
    text = "hello 世界\n吾輩は猫である。"
    vocab = CharVocab.from_text(text)
    assert vocab.vocab_size == len(set(text))
    assert vocab.decode(vocab.encode(text)) == text
    vocab.save(tmp_path / "vocab.json")
    assert CharVocab.load(tmp_path / "vocab.json").itos == vocab.itos
