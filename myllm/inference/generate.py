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


def generate_batch(
    model,
    prompt_ids: list[int],
    n_samples: int,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    stop_ids: set[int] | None = None,
) -> list[list[int]]:
    """同じプロンプトから n_samples 本を**まとめて**生成する(Phase 10、GRPO 用)。

    なぜ要るか:1 本ずつ生成すると 209 tok/s しか出ない。小さいモデルの生成は重みの読み出しで
    律速されるので、同じ重みで複数系列を同時に進めれば実測 batch 8 で 5.1 倍、batch 32 で 15.3 倍になる
    (`scripts/bench_generate.py`)。GRPO は 1 ステップで G × プロンプト数の系列を生成するため、
    ここが全体の 9 割以上を占める。

    **プロンプトが全系列で同一なのでパディングが要らない**(GRPO は同じ問題に G サンプルを取る)。
    長さの違うプロンプトを混ぜる場合は左パディングと attention マスクが必要で、ここでは扱わない。

    停止:stop_ids のトークンを出した系列はそこで確定し、以降は生成を続けても結果に含めない
    (MLX はバッチ内の一部だけ止められないので、全系列が止まるか max_new_tokens に達するまで回す。
    早く止まった系列の分は捨てる計算になるが、バッチ化の利得の方がはるかに大きい)。
    """
    if not prompt_ids:
        raise ValueError("プロンプトが空")
    if n_samples < 1:
        raise ValueError("n_samples は 1 以上")
    stop_ids = stop_ids or set()
    max_len = model.config.max_seq_len
    caches = make_caches(len(model.blocks))
    x = mx.array([list(prompt_ids)] * n_samples)
    logits = model(x, caches=caches)[:, -1]

    outputs: list[list[int]] = [[] for _ in range(n_samples)]
    done = [False] * n_samples
    for _ in range(max_new_tokens):
        if len(prompt_ids) + len(outputs[0]) >= max_len:
            break
        nxt = sample_next_token(logits, temperature, top_k, top_p)
        mx.eval(nxt)
        toks = nxt.tolist()
        for i, tok in enumerate(toks):
            if not done[i]:
                if tok in stop_ids:
                    done[i] = True
                else:
                    outputs[i].append(tok)
        if all(done):
            break
        logits = model(nxt[:, None], caches=caches)[:, -1]
    return outputs
