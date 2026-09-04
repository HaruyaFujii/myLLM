"""MyLLM 本体(PyTorch 参照実装)。

    input_ids (B, T)
      → token embedding (+ 学習位置埋め込み、GPT-2 型のとき)
      → TransformerBlock × n_layers
      → 最終 Norm
      → lm_head (d → vocab):次トークンの logits (B, T, V)

`inputs_embeds` でも入力できるようにしてある。Phase 12 で画像・音声のエンコーダ出力を
トークン埋め込みの代わりに差し込むための Interface(いまは使わない)。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from myllm.model.config import ModelConfig
from myllm.model.torch_ref.block import TransformerBlock
from myllm.model.torch_ref.norm import build_norm
from myllm.training.losses import cross_entropy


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
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = build_norm(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            # 入力 Embedding と出力 head で同じ行列を使う。語彙 × d のパラメータを 1 つ節約し、
            # 「似た文脈で出るトークンは似た埋め込みを持つ」という対称性も入る
            self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        # 残差に足される出力射影(wo, down)は層数に応じて小さく初期化する(GPT-2 の作法)。
        # n_layers 個の残差が足し上がって分散が膨らむのを防ぐ
        for name, p in self.named_parameters():
            if name.endswith(("attn.wo.weight", "mlp.down.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layers))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        if self.pos_emb is not None:
            positions = torch.arange(input_ids.shape[1], device=input_ids.device)
            x = x + self.pos_emb(positions)
        return x

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """戻り値は (logits (B, T, V), loss または None)。targets (B, T) を渡すと loss も計算する。"""
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("input_ids と inputs_embeds のどちらか一方を渡す")
        x = self.embed(input_ids) if input_ids is not None else inputs_embeds
        assert x is not None
        if x.shape[1] > self.config.max_seq_len:
            raise ValueError(
                f"系列長 {x.shape[1]} が max_seq_len {self.config.max_seq_len} を超えている"
            )
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        return logits, loss

    def n_params(self) -> int:
        # tie しているとき lm_head.weight と tok_emb.weight は同一オブジェクトなので二重に数えない
        return sum(p.numel() for p in self.parameters())
