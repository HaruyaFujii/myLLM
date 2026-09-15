"""MyLLM のモデル設定(PyTorch 参照実装と MLX 主実装が共有する)。

フラグで GPT-2 型と Llama/Qwen 型を切り替えられる。
  GPT-2 型 : LayerNorm(bias あり)、GELU MLP、学習位置埋め込み、MHA、Linear に bias
  Llama 型 : RMSNorm、SwiGLU MLP、RoPE、GQA、Linear に bias なし
Phase 4 で前者から後者へ段階的に置き換え、それぞれの効果を比べる。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import yaml

NormType = Literal["layernorm", "rmsnorm"]
Activation = Literal["gelu", "swiglu"]
PosEncoding = Literal["learned", "rope"]


@dataclass
class ModelConfig:
    vocab_size: int = 32808  # BPE 32768 + 特殊トークン 40(Phase 3)
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    n_kv_heads: int | None = None  # None なら n_heads(通常の MHA)。小さくすると GQA
    d_ff: int | None = None  # None なら activation に応じた既定値(下記 __post_init__)
    max_seq_len: int = 512
    norm_type: NormType = "rmsnorm"
    activation: Activation = "swiglu"
    pos_encoding: PosEncoding = "rope"
    rope_theta: float = 10000.0
    tie_embeddings: bool = True  # 入力 Embedding と出力 head の重みを共有する
    bias: bool = False  # Linear 層に bias を持たせるか(GPT-2: True、Llama: False)
    dropout: float = 0.0
    norm_eps: float = 1e-5
    # MLX のみ:mx.fast.scaled_dot_product_attention(融合カーネル)を使う。自作版と一致確認済み(tests/test_kv_cache.py)
    fast_attention: bool = False
    # MLX のみ:mx.fast.rms_norm / mx.fast.rope(融合カーネル)。自作版と一致確認済み(tests/test_fast_kernels.py)
    fast_kernels: bool = False
    # MoE(Phase 11、MLX のみ)。moe_experts > 0 で MLP を expert に分ける。d_ff は 1 expert の隠れ次元
    moe_experts: int = 0
    moe_top_k: int = 2
    name: str = field(default="myllm", compare=False)

    def __post_init__(self) -> None:
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.d_ff is None:
            # GELU MLP は 4d が慣例。SwiGLU は 3 つの行列を持つので、パラメータ数を揃えるために
            # 8/3 d を 64 の倍数に丸める(Llama の作法)
            self.d_ff = (
                4 * self.d_model
                if self.activation == "gelu"
                else _round_up(int(8 * self.d_model / 3), 64)
            )
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} は n_heads={self.n_heads} で割り切れる必要がある"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads={self.n_heads} は n_kv_heads={self.n_kv_heads} の倍数である必要がある"
            )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    # ------------------------------------------------------------------
    # パラメータ数の見積り(実装と一致することを tests/test_model.py で確認する)
    # ------------------------------------------------------------------

    def n_params(self, include_embeddings: bool = True) -> int:
        d, kv, hd, ff = self.d_model, self.n_kv_heads, self.head_dim, self.d_ff
        assert kv is not None and ff is not None
        b = 1 if self.bias else 0
        # Attention: Q (d→d)、K・V (d→kv·hd)、O (d→d)
        attn = d * d + 2 * d * (kv * hd) + d * d + b * (d + 2 * kv * hd + d)
        # MLP
        mlp = (
            (d * ff + ff * d + b * (ff + d))
            if self.activation == "gelu"
            else (3 * d * ff + b * (2 * ff + d))
        )
        if self.moe_experts > 0:
            # expert E 個の SwiGLU(bias なし)+ ルータ d → E
            mlp = self.moe_experts * 3 * d * ff + d * self.moe_experts
        # Norm: LayerNorm は scale + bias、RMSNorm は scale のみ。ブロックに 2 つ + 最終 1 つ
        norm = 2 * d if self.norm_type == "layernorm" else d
        per_layer = attn + mlp + 2 * norm
        total = self.n_layers * per_layer + norm
        if include_embeddings:
            total += self.vocab_size * d  # token embedding
            if self.pos_encoding == "learned":
                total += self.max_seq_len * d
            if not self.tie_embeddings:
                total += self.vocab_size * d  # lm head
        return total

    def n_active_params(self, include_embeddings: bool = True) -> int:
        """1 トークンの計算に使うパラメータ数。MoE では top_k 個の expert 分だけ数える。"""
        total = self.n_params(include_embeddings)
        if self.moe_experts == 0:
            return total
        assert self.d_ff is not None
        idle = (self.moe_experts - self.moe_top_k) * 3 * self.d_model * self.d_ff
        return total - self.n_layers * idle

    def n_params_str(self) -> str:
        n = self.n_params()
        return f"{n / 1e6:.1f}M" if n < 1e9 else f"{n / 1e9:.2f}B"

    # ------------------------------------------------------------------
    # YAML
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> ModelConfig:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(**data)

    # ------------------------------------------------------------------
    # プリセット
    # ------------------------------------------------------------------

    @classmethod
    def gpt2_style(cls, **overrides) -> ModelConfig:
        base = dict(norm_type="layernorm", activation="gelu", pos_encoding="learned", bias=True)
        return cls(**(base | overrides))

    @classmethod
    def llama_style(cls, **overrides) -> ModelConfig:
        base = dict(norm_type="rmsnorm", activation="swiglu", pos_encoding="rope", bias=False)
        return cls(**(base | overrides))


def _round_up(x: int, multiple: int) -> int:
    return ((x + multiple - 1) // multiple) * multiple
