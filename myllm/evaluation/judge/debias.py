"""Judge のバイアス対策。

位置バイアス:LLM は先に提示された応答(A)を好みがちである(Zheng et al. 2023)。
  → A/B を入れ替えて 2 回問い合わせ、両方で同じ側が勝ったときだけ勝ちとし、食い違えば引き分けにする。
  2 回の生の判定は `PairVerdict` に残す(位置バイアスの大きさを後から測るため。`myllm/evaluation/bias.py`)。
ばらつき:temperature 0 でも出力は揺れることがある。
  → n 回問い合わせて多数決(majority vote)。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from myllm.evaluation.judge.base import Judge, Preference, Winner


def flip_winner(winner: Winner) -> Winner:
    """A/B を入れ替えて聞いた判定の勝者を、元の a/b の呼び方に戻す。"""
    return "a" if winner == "b" else "b" if winner == "a" else "tie"


@dataclass(frozen=True)
class PairVerdict:
    """位置を入れ替えた 2 回の判定と、それを合わせた最終判定。winner はすべて元の a/b で表す。

    first : a を先(スロット A)に見せたときの判定
    second: b を先(スロット A)に見せたときの判定(winner は元の a/b に戻してある)
    final : 2 回が一致すればその勝者、食い違えば引き分け
    """

    first: Preference
    second: Preference
    final: Preference

    @property
    def position_dependent(self) -> bool:
        """見せる順番で判定が変わったか。"""
        return self.first.winner != self.second.winner


def compare_both_orders(judge: Judge, prompt: str, a: str, b: str) -> PairVerdict:
    """(a, b) と (b, a) の順で 1 回ずつ判定し、両方の生の判定を保持して返す。"""
    first = judge.compare(prompt, a, b)
    swapped = judge.compare(prompt, b, a)
    second = Preference(flip_winner(swapped.winner), swapped.confidence, swapped.reason)
    if first.winner == second.winner:
        conf = (first.confidence + second.confidence) / 2
        final = Preference(first.winner, conf, f"{first.reason} / {second.reason}")
    else:
        final = Preference("tie", 0.0, f"position-dependent: {first.winner} vs {second.winner}")
    return PairVerdict(first, second, final)


def compare_debiased(judge: Judge, prompt: str, a: str, b: str) -> Preference:
    """位置を入れ替えた 2 回の判定が一致したときだけ勝敗を返す。"""
    return compare_both_orders(judge, prompt, a, b).final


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
