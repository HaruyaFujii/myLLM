"""自己回帰生成(MLX)。

  1. prefill:プロンプト全体を 1 回 forward して KV Cache を埋め、最後の位置の logits を得る
  2. decode:サンプリングした 1 トークンだけを forward(キャッシュ利用)し、logits を得る … を繰り返す
停止条件:max_new_tokens に達する、または stop_ids のトークンが出る。
"""

from __future__ import annotations

from collections.abc import Iterator

import mlx.core as mx

from myllm.inference.kv_cache import make_caches
from myllm.inference.sampling_mlx import sample_next_token


def generate_tokens(
    model,
    prompt_ids: list[int],
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    stop_ids: set[int] | None = None,
    use_cache: bool = True,
) -> Iterator[int]:
    """トークン ID を 1 つずつ yield する。use_cache=False は検証用(毎回全系列を forward)。"""
    n_layers = len(model.blocks)
    max_len = model.config.max_seq_len
    ids = list(prompt_ids)
    if not ids:
        raise ValueError("プロンプトが空")
    caches = make_caches(n_layers) if use_cache else None
    stop_ids = stop_ids or set()

    x = mx.array([ids])
    for _ in range(max_new_tokens):
        if len(ids) >= max_len:
            break
        if caches is not None:
            logits = model(x, caches=caches)[:, -1]  # 新しいトークンだけを入力
        else:
            logits = model(mx.array([ids]))[:, -1]  # 全系列を毎回入力
        nxt = sample_next_token(logits, temperature, top_k, top_p)
        mx.eval(nxt)
        tok = int(nxt.item())
        ids.append(tok)
        if tok in stop_ids:
            break
        yield tok
        x = nxt[None, :]  # 次の入力は今出したトークン 1 個


def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int | None = None,
    top_p: float | None = 0.95,
    stop_at_endoftext: bool = True,
) -> str:
    """文字列プロンプト → 生成テキスト(プロンプトは含まない)。"""
    from myllm.tokenizer.special import ENDOFTEXT

    prompt_ids = tokenizer.encode(prompt)
    stop = {tokenizer.special_tokens[ENDOFTEXT]} if stop_at_endoftext else set()
    out = list(generate_tokens(model, prompt_ids, max_new_tokens, temperature, top_k, top_p, stop))
    return tokenizer.decode(out)
