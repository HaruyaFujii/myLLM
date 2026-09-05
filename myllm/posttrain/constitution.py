"""Constitution(原則集)の読み込みと、Judge への適用(Phase 9)。

`configs/constitution.yaml` に「どういう回答を良い回答とするか」を原則として書く。各原則は
  principle: 原則そのもの、critique: 批評のための問い、compare: ペア比較のための問い
を持つ。ここでは YAML を読み、Judge の 3 操作(compare / score / critique_revise)に原則を差し込む。

原則を足す・削る(`select` / `without`)と Judge の判定が変わり、それが選好ラベル → DPO → モデルの
「性格」に伝わる。これが Phase 9 の主実験。
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import yaml

from myllm.evaluation.judge.base import LLMJudge, Preference, Score


@dataclass(frozen=True)
class Principle:
    id: str
    principle: str
    critique: str
    compare: str


@dataclass(frozen=True)
class Constitution:
    principles: tuple[Principle, ...]

    @classmethod
    def load(cls, path: Path) -> Constitution:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        principles = tuple(Principle(**p) for p in data["principles"])
        ids = [p.id for p in principles]
        if len(set(ids)) != len(ids):
            raise ValueError(f"原則の id が重複: {ids}")
        if not principles:
            raise ValueError("原則がない")
        return cls(principles)

    @property
    def ids(self) -> list[str]:
        return [p.id for p in self.principles]

    def select(self, ids: Iterable[str]) -> Constitution:
        """指定した id だけ(指定順)。実験で原則を絞るときに使う。"""
        by_id = {p.id: p for p in self.principles}
        unknown = [i for i in ids if i not in by_id]
        if unknown:
            raise KeyError(f"未知の原則: {unknown}")
        return Constitution(tuple(by_id[i] for i in ids))

    def without(self, *ids: str) -> Constitution:
        """指定した id を除く。"""
        return self.select([i for i in self.ids if i not in ids])

    def principle_texts(self) -> list[str]:
        return [f"{p.id}: {p.principle}" for p in self.principles]

    def compare_questions(self) -> list[str]:
        return [f"{p.id}: {p.compare}" for p in self.principles]

    def critique_questions(self) -> list[str]:
        return [f"{p.id}: {p.critique}" for p in self.principles]

    def rubric(self) -> str:
        """score 用のルーブリック(原則の箇条書き)。"""
        return "\n".join(f"- {t}" for t in self.principle_texts())


class PrincipledJudge:
    """LLMJudge に Constitution を差し込んだ Judge。`Judge` プロトコルを満たすので位置スワップなどはそのまま使える。"""

    def __init__(self, judge: LLMJudge, constitution: Constitution) -> None:
        self.judge = judge
        self.constitution = constitution
        self.name = f"{judge.name}+constitution[{','.join(constitution.ids)}]"

    def compare(self, prompt: str, a: str, b: str) -> Preference:
        return self.judge.compare(prompt, a, b, principles=self.constitution.compare_questions())

    def score(self, prompt: str, response: str, rubric: str | None = None) -> Score:
        return self.judge.score(prompt, response, rubric or self.constitution.rubric())

    def critique_revise(
        self, prompt: str, response: str, principles: list[str] | None = None
    ) -> str:
        return self.judge.critique_revise(
            prompt, response, principles or self.constitution.critique_questions()
        )
