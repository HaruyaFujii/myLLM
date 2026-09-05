"""方策からのサンプリング(Phase 9):各プロンプトに N 個の応答を生成し、選好ラベル付けの材料にする。

同じプロンプトに temperature > 0 で複数回生成すると、内容・長さ・正確さの違う応答が得られる。
Judge がそのペアに優劣を付けたものが選好データ (prompt, chosen, rejected) になる。
seed をプロンプト・サンプル番号ごとに固定するので、同じ設定なら同じ応答が出る(再現性)。
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import mlx.core as mx

from myllm.inference.chat import chat_reply
from myllm.posttrain.chat_template import Message
from myllm.tokenizer.bpe import BPETokenizer

DEFAULT_TEMPERATURE = 0.8  # 多様性のため SFT の評価(0.7)より少し高め
DEFAULT_TOP_P = 0.9


def prompt_messages(messages: list[Message]) -> list[Message]:
    """会話から「最後の user 発話まで」を取り出す(末尾の assistant 発話は捨てる)。SFT データをプロンプトに流用するため。"""
    last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
    if last_user < 0:
        raise ValueError("user 発話がない")
    return list(messages[: last_user + 1])


def sample_responses(
    model,
    tok: BPETokenizer,
    messages: list[Message],
    n: int,
    max_new_tokens: int = 256,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float | None = DEFAULT_TOP_P,
    seed: int = 0,
) -> list[str]:
    """同じプロンプトに n 個の応答。サンプル i の seed は seed + i。"""
    outs = []
    for i in range(n):
        mx.random.seed(seed + i)
        outs.append(chat_reply(model, tok, messages, max_new_tokens, temperature, top_p))
    return outs


def sample_to_jsonl(
    model,
    tok: BPETokenizer,
    prompts: Iterable[dict],
    out_path: Path,
    n: int,
    max_new_tokens: int = 256,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float | None = DEFAULT_TOP_P,
    seed: int = 0,
    limit: int | None = None,
) -> int:
    """prompts({"id", "messages"} の列)ごとに n 応答を生成し、{"id", "messages", "responses"} を追記する。

    out_path に既にある id は飛ばす(中断・再開できる)。戻り値は今回生成したプロンプト数。
    """
    done: set[str] = set()
    if out_path.exists():
        with out_path.open(encoding="utf-8") as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_new = 0
    with out_path.open("a", encoding="utf-8") as f:
        for i, row in enumerate(prompts):
            if limit is not None and i >= limit:
                break
            if row["id"] in done:
                continue
            messages = prompt_messages(row["messages"])
            # プロンプトごとに seed をずらす(i 番目のプロンプトの j 番目のサンプル = seed + i*n + j)
            responses = sample_responses(
                model, tok, messages, n, max_new_tokens, temperature, top_p, seed + i * n
            )
            f.write(
                json.dumps(
                    {"id": row["id"], "messages": messages, "responses": responses},
                    ensure_ascii=False,
                )
                + "\n"
            )
            f.flush()
            n_new += 1
    return n_new
