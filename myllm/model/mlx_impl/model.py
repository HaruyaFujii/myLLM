"""MyLLM 本体(MLX 主実装)。`torch_ref/model.py` の忠実な移植。

    input_ids (B, T)
      → token embedding (+ 学習位置埋め込み、GPT-2 型のとき)
      → TransformerBlock × n_layers
      → 最終 Norm
      → lm_head (d → vocab):次トークンの logits (B, T, V)

`inputs_embeds` でも入力できるようにしてある(Phase 12 で画像・音声エンコーダ出力を差し込む
Interface。いまは使わない)。loss はここでは計算しない(学習ループ側で `mx.value_and_grad` と
組み合わせて計算する)。

tie_embeddings=True のときは `lm_head` パラメータを作らず、`tok_emb.as_linear` で出力射影を行う。
PyTorch 版では tie 時に `lm_head.weight` が `tok_emb.weight` と同一オブジェクトになり
`named_parameters()` に現れなくなるので、こうすることで両実装のパラメータ名集合が一致する。
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from myllm.inference.kv_cache import KVCache
from myllm.model.config import ModelConfig
from myllm.model.mlx_impl.block import TransformerBlock
from myllm.model.mlx_impl.norm import build_norm


class MyLLM(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = (
            nn.Embedding(config.max_seq_len, config.d_model)
            if config.pos_encoding == "learned"
            else None
        )
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = [TransformerBlock(config) for _ in range(config.n_layers)]
        self.final_norm = build_norm(config)
        if not config.tie_embeddings:
            self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.init_weights()

    def init_weights(self) -> None:
        """PyTorch 版と同じ初期化:Linear と Embedding の weight を N(0, 0.02)、bias は 0 にする。

        残差に足される出力射影(attn.wo、mlp.down)は層数に応じてさらに小さく初期化し、
        n_layers 個の残差が足し上がって分散が膨らむのを防ぐ(GPT-2 の作法)。
        """
        std = 0.02
        for _, module in self.named_modules():
            if isinstance(module, nn.Linear):
                module.weight = mx.random.normal(module.weight.shape, scale=std)
                if "bias" in module:
                    module.bias = mx.zeros(module.bias.shape)
            elif isinstance(module, nn.Embedding):
                module.weight = mx.random.normal(module.weight.shape, scale=std)
        proj_std = std / math.sqrt(2 * self.config.n_layers)
        for block in self.blocks:
            block.attn.wo.weight = mx.random.normal(block.attn.wo.weight.shape, scale=proj_std)
            if hasattr(block.mlp, "down_w"):  # MoE:expert ごとの down 射影
                block.mlp.down_w = mx.random.normal(block.mlp.down_w.shape, scale=proj_std)
            else:
                block.mlp.down.weight = mx.random.normal(
                    block.mlp.down.weight.shape, scale=proj_std
                )

    def embed(self, input_ids: mx.array, start_pos: int = 0) -> mx.array:
        x = self.tok_emb(input_ids)
        if self.pos_emb is not None:
            positions = mx.arange(start_pos, start_pos + input_ids.shape[1])
            x = x + self.pos_emb(positions)
        return x

    def __call__(
        self,
        input_ids: mx.array | None = None,
        inputs_embeds: mx.array | None = None,
        caches: list[KVCache] | None = None,
        return_aux: bool = False,
    ):
        """戻り値は logits (B, T, V)。return_aux=True なら (logits, MoE の負荷分散損失の層合計)。
        targets は受け取らない(loss は学習ループ側で計算する)。

        caches を渡すと(層ごとの KVCache のリスト)、入力は「新しく追加されたトークン」だけとみなし、
        過去のトークンはキャッシュから読む。生成ループで使う(`myllm/inference/generate.py`)。
        """
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("input_ids と inputs_embeds のどちらか一方を渡す")
        start_pos = caches[0].offset if caches else 0
        x = self.embed(input_ids, start_pos) if input_ids is not None else inputs_embeds
        assert x is not None
        if start_pos + x.shape[1] > self.config.max_seq_len:
            raise ValueError(
                f"系列長 {start_pos + x.shape[1]} が max_seq_len {self.config.max_seq_len} を超えている"
            )
        x = self.dropout(x)
        aux_total = mx.array(0.0)
        for i, block in enumerate(self.blocks):
            cache = caches[i] if caches else None
            if return_aux:
                x, aux = block(x, cache=cache, return_aux=True)
                aux_total = aux_total + aux
            else:
                x = block(x, cache=cache)
        h = self.final_norm(x)
        logits = self.tok_emb.as_linear(h) if self.config.tie_embeddings else self.lm_head(h)
        return (logits, aux_total) if return_aux else logits

    def n_params(self) -> int:
        # tie しているとき lm_head パラメータは存在しないので二重に数えない
        return sum(p.size for _, p in tree_flatten(self.parameters()))
