"""Judge の位置バイアスと冗長性(長さ)バイアスの測定(Phase 7 の実験)。

`scripts/eval.py` はペアごとに「a を先に見せた判定」「b を先に見せた判定」「両者を合わせた最終判定」と
応答本文を `eval.json` の `judge.pairs` に保存する。ここではそれを読んで次を出す。

位置バイアス
  - 順序 1 だけ / 順序 2 だけ / 位置スワップ(最終)のそれぞれで見た a の勝率。
    「スワップせずに評価していたら勝率がどう見えたか」が分かる。
  - 位置依存率:2 回の判定が食い違ったペアの割合。
  - 先頭有利率:2n 回の個別判定のうち「先(スロット A)に見せた方が勝った」割合(tie は 0.5)。
    位置に依存しない Judge なら、実力差がどれだけあっても各ペアの 2 回のうちちょうど 1 回だけ
    スロット A が勝つので、正確に 50% になる。50% からのずれが位置バイアスの大きさ。

冗長性バイアス
  - 長い方の勝率:最終判定が決着し、長さが違うペアのうち、長い方が勝った割合。
  - 長さの差 (len_a − len_b) と結果 (+1 / 0.5 / 0) の Spearman 順位相関。
  - a が長いときと短いときの a の勝率。
長さは文字数で測る(モデルごとに Tokenizer が違うので、トークン数では比べられない)。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np

from myllm.evaluation.judge.debias import PairVerdict

WIN_SCORE = {"a": 1.0, "tie": 0.5, "b": 0.0}  # a から見た得点
UNBIASED_FIRST_SLOT_RATE = 0.5  # 位置に依存しない Judge の先頭有利率


@dataclass(frozen=True)
class PairRecord:
    """1 ペア分の記録。first / second / final は a | b | tie(すべて元の a/b で表す)。"""

    prompt_id: str
    prompt: str
    a_model: str
    b_model: str
    a: str
    b: str
    first: str
    second: str
    final: str
    first_confidence: float
    second_confidence: float
    first_reason: str
    second_reason: str

    @classmethod
    def from_verdict(
        cls,
        prompt_id: str,
        prompt: str,
        a_model: str,
        b_model: str,
        a: str,
        b: str,
        verdict: PairVerdict,
    ) -> PairRecord:
        return cls(
            prompt_id=prompt_id,
            prompt=prompt,
            a_model=a_model,
            b_model=b_model,
            a=a,
            b=b,
            first=verdict.first.winner,
            second=verdict.second.winner,
            final=verdict.final.winner,
            first_confidence=verdict.first.confidence,
            second_confidence=verdict.second.confidence,
            first_reason=verdict.first.reason,
            second_reason=verdict.second.reason,
        )

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PairRecord:
        return cls(**{f.name: d[f.name] for f in fields(cls)})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def len_a(self) -> int:
        return len(self.a)

    @property
    def len_b(self) -> int:
        return len(self.b)


def group_by_rival(pairs: list[PairRecord]) -> dict[str, list[PairRecord]]:
    """b_model ごとに分ける(a は常に評価対象の MyLLM)。"""
    groups: dict[str, list[PairRecord]] = defaultdict(list)
    for p in pairs:
        groups[p.b_model].append(p)
    return dict(groups)


# ---------------------------------------------------------------------------
# 位置バイアス
# ---------------------------------------------------------------------------


def position_stats(pairs: list[PairRecord]) -> dict[str, Any]:
    n = len(pairs)
    if n == 0:
        raise ValueError("ペアがない")
    first_only = sum(WIN_SCORE[p.first] for p in pairs) / n
    second_only = sum(WIN_SCORE[p.second] for p in pairs) / n
    debiased = sum(WIN_SCORE[p.final] for p in pairs) / n
    disagreements = [p for p in pairs if p.first != p.second]
    # 順序 1 ではスロット A = a、順序 2 ではスロット A = b
    slot_a_points = sum(WIN_SCORE[p.first] + (1.0 - WIN_SCORE[p.second]) for p in pairs)
    first_slot_rate = slot_a_points / (2 * n)
    return {
        "n": n,
        "win_rate_first_only": first_only,
        "win_rate_second_only": second_only,
        "win_rate_debiased": debiased,
        "n_disagreements": len(disagreements),
        "disagreement_rate": len(disagreements) / n,
        "disagreement_patterns": dict(Counter(f"{p.first}->{p.second}" for p in disagreements)),
        "tie_rate_first": sum(p.first == "tie" for p in pairs) / n,
        "tie_rate_second": sum(p.second == "tie" for p in pairs) / n,
        "first_slot_win_rate": first_slot_rate,
        "first_slot_advantage": first_slot_rate - UNBIASED_FIRST_SLOT_RATE,
    }


# ---------------------------------------------------------------------------
# 冗長性(長さ)バイアス
# ---------------------------------------------------------------------------


def _rank(values: list[float]) -> np.ndarray:
    """同順位は平均順位にする(Spearman 用)。"""
    x = np.asarray(values, dtype=np.float64)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x: list[float], y: list[float]) -> float:
    """順位相関。どちらかが定数なら nan。"""
    if len(x) < 2 or len(set(x)) < 2 or len(set(y)) < 2:
        return float("nan")
    rx, ry = _rank(x), _rank(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def length_stats(pairs: list[PairRecord]) -> dict[str, Any]:
    n = len(pairs)
    if n == 0:
        raise ValueError("ペアがない")
    decisive_unequal = [p for p in pairs if p.final != "tie" and p.len_a != p.len_b]
    longer_wins = sum(
        (p.final == "a") == (p.len_a > p.len_b) for p in decisive_unequal
    )  # 長い方が勝った回数
    a_longer = [p for p in pairs if p.len_a > p.len_b]
    a_shorter = [p for p in pairs if p.len_a < p.len_b]
    return {
        "n": n,
        "mean_len_a": sum(p.len_a for p in pairs) / n,
        "mean_len_b": sum(p.len_b for p in pairs) / n,
        "n_decisive_unequal": len(decisive_unequal),
        "longer_win_rate": longer_wins / len(decisive_unequal)
        if decisive_unequal
        else float("nan"),
        "spearman_len_diff_vs_outcome": spearman(
            [p.len_a - p.len_b for p in pairs], [WIN_SCORE[p.final] for p in pairs]
        ),
        "win_rate_a_when_longer": (
            sum(WIN_SCORE[p.final] for p in a_longer) / len(a_longer) if a_longer else float("nan")
        ),
        "win_rate_a_when_shorter": (
            sum(WIN_SCORE[p.final] for p in a_shorter) / len(a_shorter)
            if a_shorter
            else float("nan")
        ),
        "n_a_longer": len(a_longer),
        "n_a_shorter": len(a_shorter),
    }


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def _pct(x: float) -> str:
    return "nan" if x != x else f"{x:.1%}"


def bias_report_markdown(pairs: list[PairRecord]) -> str:
    """比較対象ごとに位置・長さの統計を 1 表ずつ。eval.py のレポートと judge_analysis.md の両方で使う。"""
    if not pairs:
        return "(ペアなし)"
    a_model = pairs[0].a_model
    blocks: list[str] = []
    for rival, group in group_by_rival(pairs).items():
        ps, ls = position_stats(group), length_stats(group)
        rows = [
            f"| ペア数 | {ps['n']} |",
            f"| 勝率(a を先に見せた順序 1 だけ) | {_pct(ps['win_rate_first_only'])} |",
            f"| 勝率(b を先に見せた順序 2 だけ) | {_pct(ps['win_rate_second_only'])} |",
            f"| 勝率(位置スワップ、不一致は引き分け) | {_pct(ps['win_rate_debiased'])} |",
            f"| 位置依存率(2 回の判定が食い違ったペア) | {ps['n_disagreements']}/{ps['n']} = {_pct(ps['disagreement_rate'])} {ps['disagreement_patterns'] or ''} |",
            f"| 先頭有利率(スロット A が勝った割合、不偏なら 50.0%) | {_pct(ps['first_slot_win_rate'])} ({ps['first_slot_advantage']:+.1%}) |",
            f"| tie 率(順序 1 / 順序 2) | {_pct(ps['tie_rate_first'])} / {_pct(ps['tie_rate_second'])} |",
            f"| 平均文字数(a / b) | {ls['mean_len_a']:.0f} / {ls['mean_len_b']:.0f} |",
            f"| 長い方の勝率(決着かつ長さが違う {ls['n_decisive_unequal']} ペア) | {_pct(ls['longer_win_rate'])} |",
            f"| Spearman(len_a − len_b, 結果) | {ls['spearman_len_diff_vs_outcome']:.3f} |",
            f"| a の勝率(a が長い {ls['n_a_longer']} / 短い {ls['n_a_shorter']} ペア) | {_pct(ls['win_rate_a_when_longer'])} / {_pct(ls['win_rate_a_when_shorter'])} |",
        ]
        blocks.append(f"a = {a_model}, b = {rival}\n\n| 指標 | 値 |\n|---|---|\n" + "\n".join(rows))
    return "\n\n".join(blocks)
