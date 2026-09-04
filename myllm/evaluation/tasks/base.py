"""自作プローブタスクの形式と採点(Phase 7)。

1 タスク = JSONL の 1 行:
  {"id": "...", "category": "en_facts", "lang": "en", "kind": "mc" | "exact",
   "prompt": "...", "choices": ["...", ...] (mc のみ), "answer": "...", "meta": {...}}

採点方法:
  mc    : 各選択肢を prompt の続きとして与えたときの log 確率を比べ、最大のものを選ぶ(尤度ベース)。
          生成させて文字列を比べるより、小さなモデルでも安定して測れる。
  exact : 生成した文字列を正規化して正解と完全一致。算術・穴埋めに使う。
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class Task:
    id: str
    category: str
    lang: str
    kind: Literal["mc", "exact"]
    prompt: str
    answer: str
    choices: tuple[str, ...] = ()
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind == "mc" and (len(self.choices) < 2 or self.answer not in self.choices):
            raise ValueError(f"{self.id}: mc タスクは 2 つ以上の選択肢と、その中の正解が必要")


def load_tasks(path: Path) -> list[Task]:
    tasks = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            tasks.append(
                Task(
                    id=d["id"],
                    category=d.get("category", path.stem),
                    lang=d.get("lang", "en"),
                    kind=d["kind"],
                    prompt=d["prompt"],
                    answer=str(d["answer"]),
                    choices=tuple(d.get("choices", ())),
                    meta=d.get("meta", {}),
                )
            )
    return tasks


def save_tasks(tasks: list[Task], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for t in tasks:
            d = {
                "id": t.id,
                "category": t.category,
                "lang": t.lang,
                "kind": t.kind,
                "prompt": t.prompt,
                "answer": t.answer,
            }
            if t.choices:
                d["choices"] = list(t.choices)
            if t.meta:
                d["meta"] = t.meta
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


_TRAILING_PUNCT = re.compile(r"[\s\.。、,!！?？]+$")


def normalize_answer(text: str) -> str:
    """exact match 用の正規化:NFKC、小文字、前後空白と末尾の句読点を除く、カンマ区切り数字を詰める。"""
    text = unicodedata.normalize("NFKC", text).strip().lower()
    text = _TRAILING_PUNCT.sub("", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return text


def first_line(text: str) -> str:
    """生成結果の 1 行目(モデルが続けて喋った分を切り捨てる)。"""
    return text.strip().split("\n", 1)[0]


def score_exact(prediction: str, answer: str) -> float:
    return 1.0 if normalize_answer(first_line(prediction)) == normalize_answer(answer) else 0.0
