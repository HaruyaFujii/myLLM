"""Phase 4:PyTorch 参照実装と MLX 主実装のパリティ。

同じ重みを両方にロードし、同じ入力で logits が一致することを確認する(float32、atol 1e-4)。
GPT-2 型・Llama 型(GQA)・untied の 3 構成。Phase 1 で見たとおり、float32 の別実装同士なら
1e-5〜1e-6 の差は正常で、1e-4 を超えたら実装の違いを疑う。
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
import torch

from myllm.model.config import ModelConfig
from myllm.model.convert import (
    load_numpy_into_torch,
    load_safetensors,
    mlx_params_to_numpy,
    save_safetensors,
    torch_params_to_numpy,
    torch_to_mlx,
)
from myllm.model.mlx_impl.model import MyLLM as MlxMyLLM
from myllm.model.torch_ref.model import MyLLM as TorchMyLLM

TINY = dict(vocab_size=300, d_model=64, n_layers=2, n_heads=4, max_seq_len=32)
CONFIGS = [
    ModelConfig.gpt2_style(**TINY),
    ModelConfig.llama_style(**TINY, n_kv_heads=2),
    ModelConfig.llama_style(**TINY, n_kv_heads=1, tie_embeddings=False),
]
IDS = ["gpt2", "llama-gqa", "llama-mqa-untied"]


@pytest.mark.parametrize("cfg", CONFIGS, ids=IDS)
def test_param_names_and_counts_match(cfg: ModelConfig) -> None:
    t, m = TorchMyLLM(cfg), MlxMyLLM(cfg)
    assert sorted(torch_params_to_numpy(t)) == sorted(mlx_params_to_numpy(m))
    assert t.n_params() == m.n_params() == cfg.n_params()


@pytest.mark.parametrize("cfg", CONFIGS, ids=IDS)
def test_logits_match(cfg: ModelConfig) -> None:
    torch.manual_seed(0)
    t = TorchMyLLM(cfg).eval()
    m = MlxMyLLM(cfg)
    torch_to_mlx(t, m)

    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.no_grad():
        logits_t = t(ids)[0].numpy()
    logits_m = np.array(m(mx.array(ids.numpy())))
    assert logits_m.shape == logits_t.shape
    np.testing.assert_allclose(logits_m, logits_t, atol=1e-4, rtol=1e-4)


def test_safetensors_roundtrip_into_torch(tmp_path) -> None:
    cfg = CONFIGS[1]
    torch.manual_seed(1)
    t = TorchMyLLM(cfg).eval()
    arrays = torch_params_to_numpy(t)
    save_safetensors(arrays, tmp_path / "w.safetensors")
    t2 = TorchMyLLM(cfg).eval()
    load_numpy_into_torch(t2, load_safetensors(tmp_path / "w.safetensors"))
    ids = torch.randint(0, cfg.vocab_size, (1, 8))
    with torch.no_grad():
        torch.testing.assert_close(t(ids)[0], t2(ids)[0])
