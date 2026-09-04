"""Judge のバイアス対策。

位置バイアス:LLM は先に提示された応答(A)を好みがちである(Zheng et al. 2023)。
  → A/B を入れ替えて 2 回問い合わせ、両方で同じ側が勝ったときだけ勝ちとし、食い違えば引き分けにする。
ばらつき:temperature 0 でも出力は揺れることがある。
  → n 回問い合わせて多数決(majority vote)。
"""

from __future__ import annotations

from collections import Counter

from myllm.evaluation.judge.base import Judge, Preference, Winner


def compare_debiased(judge: Judge, prompt: str, a: str, b: str) -> Preference:
    """位置を入れ替えた 2 回の判定が一致したときだけ勝敗を返す。"""
    first = judge.compare(prompt, a, b)
    second = judge.compare(prompt, b, a)
    # 2 回目は A と B が入れ替わっているので勝者を戻す
    second_winner: Winner = "a" if second.winner == "b" else "b" if second.winner == "a" else "tie"
    if first.winner == second_winner:
        conf = (first.confidence + second.confidence) / 2
        return Preference(first.winner, conf, f"{first.reason} / {second.reason}")
    return Preference("tie", 0.0, f"position-dependent: {first.winner} vs {second_winner}")


def majority_compare(
    judge: Judge, prompt: str, a: str, b: str, n: int = 3, debiased: bool = True
) -> Preference:
    """n 回(それぞれ位置スワップ込み)判定し、最多の勝者を返す。同数なら引き分け。"""
    votes: list[Preference] = [
        compare_debiased(judge, prompt, a, b) if debiased else judge.compare(prompt, a, b)
        for _ in range(n)
    ]
    counts = Counter(v.winner for v in votes)
    (top, top_n), *rest = counts.most_common()
    if rest and rest[0][1] == top_n:
        return Preference("tie", 0.0, "split vote")
    conf = sum(v.confidence for v in votes if v.winner == top) / top_n
    return Preference(top, conf, f"{top_n}/{n} votes")
