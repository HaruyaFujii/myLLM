"""並べ替えタスク(Phase 10)。数列の昇順・降順、最大・最小。

答えが複数トークンになる(数列)ので、**形式を守れるかも同時に測れる**。
思考過程は「毎回いちばん小さいものを取り出す」選択ソートの手順で書く。
"""

from __future__ import annotations

import numpy as np

from myllm.posttrain.tasks.base import Lang, ReasoningTask


def _thought_sort(nums: list[int], descending: bool, lang: Lang) -> str:
    rest = list(nums)
    picked = []
    steps = []
    while rest:
        v = max(rest) if descending else min(rest)
        rest.remove(v)
        picked.append(v)
        if lang == "en":
            word = "largest" if descending else "smallest"
            steps.append(f"{word} remaining is {v}")
        else:
            word = "最大" if descending else "最小"
            steps.append(f"残りの{word}は {v}")
    order = ", ".join(str(v) for v in picked)
    if lang == "en":
        return "Pick repeatedly: " + "; ".join(steps) + f". Result: {order}."
    return "順に取り出す: " + "、".join(steps) + f"。結果: {order}。"


def generate(n: int, rng: np.random.Generator, lang: Lang) -> list[ReasoningTask]:
    out = []
    for i in range(n):
        k = int(rng.integers(3, 6))
        nums = [int(v) for v in rng.choice(np.arange(1, 100), size=k, replace=False)]
        kind = str(rng.choice(["asc", "desc", "max", "min"]))
        listed = ", ".join(str(v) for v in nums)
        if kind in ("asc", "desc"):
            desc = kind == "desc"
            order = sorted(nums, reverse=desc)
            answer = ", ".join(str(v) for v in order)
            if lang == "en":
                prompt = f"Sort these numbers in {'descending' if desc else 'ascending'} order: {listed}."
            else:
                prompt = f"次の数を{'大きい' if desc else '小さい'}順に並べてください: {listed}。"
            thought = _thought_sort(nums, desc, lang)
        else:
            want_max = kind == "max"
            answer = str(max(nums) if want_max else min(nums))
            if lang == "en":
                prompt = f"What is the {'largest' if want_max else 'smallest'} of these numbers: {listed}?"
                thought = f"Compare them: {listed}. The {'largest' if want_max else 'smallest'} is {answer}."
            else:
                prompt = f"次の数のうち{'最大' if want_max else '最小'}はどれですか: {listed}。"
                thought = f"比べる: {listed}。{'最大' if want_max else '最小'}は {answer}。"
        out.append(
            ReasoningTask(
                id=f"sort-{lang}-{i:05d}",
                category="sorting",
                lang=lang,
                prompt=prompt,
                answer=answer,
                thought=thought,
                meta={"kind": kind, "n": k},
            )
        )
    return out
