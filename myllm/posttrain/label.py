"""AI フィードバックによる選好ラベル付け(Phase 9、RLAIF)。

サンプル({"id", "messages", "responses": [...]})から応答のペアを選び、Constitution を差し込んだ Judge に
どちらが原則に沿うかを判定させ、(prompt, chosen, rejected) を作る。

位置スワップ(`swap=True`)は 1 ペアに 2 回問い合わせ、食い違えば捨てる(引き分けは選好にならない)。
Judge 呼び出しが半分で済む `swap=False` では、A/B の位置を乱数で決めて 1 回だけ聞く
(位置バイアスは個々のラベルに残るが、データ全体では相殺される。Phase 7 §5.1 で測った通り 27B の
先頭有利率は +0.5〜1 ポイント程度)。27B は 1 回 13 秒なので、1 万ペアなら swap あり 3 日、なしで 1.5 日。
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from itertools import combinations
from pathlib import Path

import numpy as np

from myllm.evaluation.judge.base import Judge
from myllm.evaluation.judge.debias import compare_both_orders, flip_winner
from myllm.posttrain.chat_template import Message, render


def prompt_text(messages: list[Message]) -> str:
    """Judge に見せるプロンプト:会話をテンプレート無しの読みやすい形にする。"""
    return "\n".join(f"[{m['role']}] {m['content']}" for m in messages)


def choose_pairs(
    n_responses: int, pairs_per_prompt: int, rng: np.random.Generator
) -> list[tuple[int, int]]:
    """応答 n 個から比較するペアを選ぶ。全組み合わせ以下なら重複なくランダムに。"""
    all_pairs = list(combinations(range(n_responses), 2))
    if pairs_per_prompt >= len(all_pairs):
        return all_pairs
    idx = rng.choice(len(all_pairs), size=pairs_per_prompt, replace=False)
    return [all_pairs[i] for i in sorted(idx)]


def label_prompt(
    judge: Judge,
    row: dict,
    pairs_per_prompt: int,
    swap: bool,
    rng: np.random.Generator,
) -> list[dict]:
    """1 プロンプト分の選好ペアを返す(引き分け・位置依存のペアは含めない)。"""
    messages: list[Message] = row["messages"]
    responses: list[str] = row["responses"]
    prompt = prompt_text(messages)
    out = []
    for i, j in choose_pairs(len(responses), pairs_per_prompt, rng):
        a, b = responses[i], responses[j]
        if swap:
            verdict = compare_both_orders(judge, prompt, a, b)
            winner, confidence, reason = (
                verdict.final.winner,
                verdict.final.confidence,
                verdict.final.reason,
            )
        else:
            # 位置を乱数で決めて 1 回だけ聞く。b を先に見せたときは勝者を元の a/b に戻す
            flipped = bool(rng.integers(0, 2))
            pref = judge.compare(prompt, b, a) if flipped else judge.compare(prompt, a, b)
            winner = flip_winner(pref.winner) if flipped else pref.winner
            confidence, reason = pref.confidence, pref.reason
        if winner == "tie":
            continue
        chosen, rejected = (a, b) if winner == "a" else (b, a)
        out.append(
            {
                "id": row["id"],
                "prompt": messages,
                "chosen": chosen,
                "rejected": rejected,
                "pair": [i, j],
                "judge": judge.name,
                "swap": swap,
                "confidence": confidence,
                "reason": reason,
            }
        )
    return out


def label_to_jsonl(
    judge: Judge,
    samples: Iterable[dict],
    out_path: Path,
    pairs_per_prompt: int = 2,
    swap: bool = True,
    seed: int = 0,
    limit: int | None = None,
    progress_every: int = 10,
) -> tuple[int, int]:
    """samples を順にラベル付けして out_path に追記する。既にある id は飛ばす。戻り値は (処理したプロンプト数, 書いたペア数)。"""
    done: set[str] = set()
    if out_path.exists():
        with out_path.open(encoding="utf-8") as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_prompts = n_pairs = 0
    with out_path.open("a", encoding="utf-8") as f:
        for i, row in enumerate(samples):
            if limit is not None and i >= limit:
                break
            if row["id"] in done:
                continue
            for pair in label_prompt(judge, row, pairs_per_prompt, swap, rng):
                f.write(json.dumps(pair, ensure_ascii=False) + "\n")
                n_pairs += 1
            f.flush()
            n_prompts += 1
            if progress_every and n_prompts % progress_every == 0:
                print(f"  {n_prompts} prompts → {n_pairs} pairs", flush=True)
    return n_prompts, n_pairs


__all__ = ["choose_pairs", "label_prompt", "label_to_jsonl", "prompt_text", "render"]
