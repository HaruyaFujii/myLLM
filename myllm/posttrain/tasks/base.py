"""検証可能タスクの共通定義(Phase 10)。

**「答えが自動で検証できる問題」だけを扱う。** 報酬を人や Judge に頼らず計算できるので、
GRPO(RLVR、Tulu 3)の報酬がそのまま作れる。Phase 7 の Judge は開放的な問題用で、ここでは使わない。

各タスクは 3 つを持つ:
  prompt   : 問題文(日英)
  answer   : 正解の文字列
  thought  : **思考過程のテンプレート**。問題を自分で作っているので、答えだけでなく解き方も書ける。
             Qwen に解かせて蒸留する(計画の当初案)と 200 時間かかるが、テンプレートならゼロ秒で、
             しかも常に正しく一貫している。小型モデルに形式と手順を教える目的にはこちらが優る。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

Lang = Literal["en", "ja"]


@dataclass(frozen=True)
class ReasoningTask:
    id: str
    category: str
    lang: Lang
    prompt: str
    answer: str
    thought: str  # <|think|> の中に入れる手順
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "category": self.category,
            "lang": self.lang,
            "prompt": self.prompt,
            "answer": self.answer,
            "thought": self.thought,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> ReasoningTask:
        return cls(
            id=d["id"],
            category=d["category"],
            lang=d["lang"],
            prompt=d["prompt"],
            answer=d["answer"],
            thought=d["thought"],
            meta=d.get("meta", {}),
        )


def normalize_answer(text: str) -> str:
    """比較用に答えを正規化する。

    全角数字を半角に、桁区切りのカンマと空白を除き、末尾の句点を落とす。
    「68」「68。」「 68 」「６８」をすべて同じとみなす。**厳しすぎる一致判定は
    「解けているのに不正解」を生み、GRPO の報酬を壊す**ので、表記ゆれはここで吸収する。
    """
    text = text.strip()
    text = text.translate(str.maketrans("０１２３４５６７８９", "0123456789"))
    text = re.sub(r"[,\s]", "", text)
    return text.rstrip("。.")


def verify_exact(predicted: str, answer: str) -> bool:
    """正規化してから完全一致で判定する。"""
    return normalize_answer(predicted) == normalize_answer(answer)
