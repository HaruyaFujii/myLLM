"""論理タスク(Phase 10)。三段論法と真偽の組み合わせ。

**GRPO の学習に使わず、汎化の測定に取っておく**(plan_10 の実験項目)。算術・カウント・
並べ替えで学んだ「思考してから答える」形式が、学習していない種類の問題にも移るかを見る。
"""

from __future__ import annotations

import numpy as np

from myllm.posttrain.tasks.base import Lang, ReasoningTask

# (複数形, 単数形, 日本語)
GROUPS = [
    ("cats", "cat", "ねこ"),
    ("birds", "bird", "とり"),
    ("robots", "robot", "ロボット"),
    ("flowers", "flower", "はな"),
    ("students", "student", "学生"),
    ("fish", "fish", "さかな"),
]
PROPS = [("small", "小さい"), ("blue", "青い"), ("fast", "速い"), ("quiet", "静かだ")]
NAMES = [("Mia", "ミア"), ("Ken", "ケン"), ("Ana", "アナ"), ("Ryo", "リョウ")]


def generate(n: int, rng: np.random.Generator, lang: Lang) -> list[ReasoningTask]:
    out = []
    for i in range(n):
        gp, gs, gj = GROUPS[int(rng.integers(0, len(GROUPS)))]
        prop_en, prop_ja = PROPS[int(rng.integers(0, len(PROPS)))]
        name_en, name_ja = NAMES[int(rng.integers(0, len(NAMES)))]
        is_member = bool(rng.integers(0, 2))
        if lang == "en":
            prompt = (
                f"All {gp} are {prop_en}. {name_en} is "
                f"{'a ' + gs if is_member else 'not a ' + gs}. "
                f"Is {name_en} {prop_en}? Answer yes, no, or unknown."
            )
            if is_member:
                answer = "yes"
                thought = (
                    f"{name_en} is a {gs}. Every {gs} is {prop_en}. "
                    f"So {name_en} must be {prop_en}. The answer is {answer}."
                )
            else:
                answer = "unknown"
                thought = (
                    f"{name_en} is not a {gs}. The rule only covers {gp}, "
                    f"so it says nothing about {name_en}. The answer is {answer}."
                )
        else:
            prompt = (
                f"{gj}はすべて{prop_ja}。{name_ja}は"
                f"{gj + 'である' if is_member else gj + 'ではない'}。"
                f"{name_ja}は{prop_ja}ですか。はい・いいえ・わからない で答えてください。"
            )
            if is_member:
                answer = "はい"
                thought = (
                    f"{name_ja}は{gj}である。{gj}はすべて{prop_ja}。"
                    f"よって{name_ja}も{prop_ja}。答えは{answer}。"
                )
            else:
                answer = "わからない"
                thought = (
                    f"{name_ja}は{gj}ではない。規則は{gj}についてしか述べていないので、"
                    f"{name_ja}については判断できない。答えは{answer}。"
                )
        out.append(
            ReasoningTask(
                id=f"logic-{lang}-{i:05d}",
                category="logic",
                lang=lang,
                prompt=prompt,
                answer=answer,
                thought=thought,
                meta={"is_member": is_member},
            )
        )
    return out
