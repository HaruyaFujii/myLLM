"""複数の Judge の判定の一致率(Phase 7 の実験:Qwen Judge vs Claude Judge)。

判定は a | b | tie の 3 値。指標:
  - 一致率:同じ判定を出したペアの割合。
  - Cohen の κ:偶然の一致を差し引いた一致度。κ = (p_o − p_e) / (1 − p_e)。
    p_o は観測一致率、p_e は各 Judge の判定分布から期待される偶然の一致率。
    片方がほぼ全部同じ判定(v0.2 vs Qwen のように全敗)だと p_e が 1 に近づき κ は不安定になるので、
    一致率と決着ペア限定の一致率も並べて読む。
  - 決着一致率:両方が tie でないペアのうち、同じ側を選んだ割合(勝者の向きの一致だけを見る)。
"""

from __future__ import annotations

import math
from collections import Counter
from itertools import combinations

LABELS = ("a", "b", "tie")
WIN_SCORE = {"a": 1.0, "tie": 0.5, "b": 0.0}


def agreement_rate(x: list[str], y: list[str]) -> float:
    _check(x, y)
    return sum(p == q for p, q in zip(x, y, strict=True)) / len(x)


def cohen_kappa(x: list[str], y: list[str]) -> float:
    _check(x, y)
    n = len(x)
    p_o = agreement_rate(x, y)
    cx, cy = Counter(x), Counter(y)
    p_e = sum((cx[label] / n) * (cy[label] / n) for label in LABELS)
    if math.isclose(p_e, 1.0):
        return float("nan")
    return (p_o - p_e) / (1.0 - p_e)


def decisive_agreement(x: list[str], y: list[str]) -> tuple[float, int]:
    """(両方が決着したペアでの一致率, そのペア数)。"""
    _check(x, y)
    pairs = [(p, q) for p, q in zip(x, y, strict=True) if p != "tie" and q != "tie"]
    if not pairs:
        return float("nan"), 0
    return sum(p == q for p, q in pairs) / len(pairs), len(pairs)


def win_rate(x: list[str]) -> float:
    return sum(WIN_SCORE[v] for v in x) / len(x)


def agreement_report_markdown(verdicts: dict[str, list[str]]) -> str:
    """Judge 名 → 判定列(同じペア順)から、各 Judge の勝率と Judge 同士の一致指標の表を作る。"""
    names = list(verdicts)
    if len(names) < 1:
        return "(判定なし)"
    lines = ["| Judge | ペア数 | a の勝率 | a / b / tie |", "|---|---|---|---|"]
    for name in names:
        v = verdicts[name]
        c = Counter(v)
        lines.append(
            f"| {name} | {len(v)} | {win_rate(v):.1%} | {c['a']} / {c['b']} / {c['tie']} |"
        )
    if len(names) >= 2:
        lines += [
            "",
            "| Judge X | Judge Y | 一致率 | Cohen κ | 決着ペアの一致率(n) |",
            "|---|---|---|---|---|",
        ]
        for nx, ny in combinations(names, 2):
            x, y = verdicts[nx], verdicts[ny]
            dec, n_dec = decisive_agreement(x, y)
            lines.append(
                f"| {nx} | {ny} | {agreement_rate(x, y):.1%} | {_fmt(cohen_kappa(x, y))} | {_fmt_pct(dec)} ({n_dec}) |"
            )
    return "\n".join(lines)


def _check(x: list[str], y: list[str]) -> None:
    if len(x) != len(y) or not x:
        raise ValueError(f"判定列の長さが違うか空: {len(x)} vs {len(y)}")
    bad = {v for v in (*x, *y) if v not in LABELS}
    if bad:
        raise ValueError(f"未知の判定: {bad}")


def _fmt(x: float) -> str:
    return "nan" if x != x else f"{x:.3f}"


def _fmt_pct(x: float) -> str:
    return "nan" if x != x else f"{x:.1%}"
