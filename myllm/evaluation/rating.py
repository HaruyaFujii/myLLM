"""ペア比較の結果を 1 次元のレーティングにまとめる(Bradley-Terry と Elo)。

Bradley-Terry:モデル i が j に勝つ確率を p_i / (p_i + p_j) とおき、対戦結果の尤度を最大化する。
  反復式(Zermelo / MM アルゴリズム):p_i ← W_i / Σ_j n_ij / (p_i + p_j)   (W_i = i の勝数、n_ij = 対戦数)
  順序に依存せず、全対戦をまとめて推定する。評価の集計にはこちらを使う。
Elo:対戦を順に処理し、期待勝率との差で更新する。オンライン向きで、順序に依存する。
  RLHF の報酬モデル(Bradley-Terry 型の損失)と同じ確率モデルなので、Phase 9 の理解にもつながる。
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Match:
    a: str
    b: str
    winner: str  # "a" | "b" | "tie"


def win_matrix(matches: Iterable[Match]) -> dict[str, dict[str, float]]:
    """wins[i][j] = i が j に勝った回数(引き分けは 0.5 ずつ)。"""
    wins: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for m in matches:
        if m.winner == "a":
            wins[m.a][m.b] += 1.0
        elif m.winner == "b":
            wins[m.b][m.a] += 1.0
        else:
            wins[m.a][m.b] += 0.5
            wins[m.b][m.a] += 0.5
    return wins


def bradley_terry(matches: list[Match], iters: int = 200, tol: float = 1e-8) -> dict[str, float]:
    """MM アルゴリズムで強さ p_i を推定し、log スコア(平均 0)で返す。"""
    wins = win_matrix(matches)
    names = sorted({m.a for m in matches} | {m.b for m in matches})
    if len(names) < 2:
        return {n: 0.0 for n in names}
    games: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for m in matches:
        games[m.a][m.b] += 1.0
        games[m.b][m.a] += 1.0
    p = {n: 1.0 for n in names}
    for _ in range(iters):
        new_p = {}
        for i in names:
            w_i = sum(wins[i].values())
            denom = sum(n_ij / (p[i] + p[j]) for j, n_ij in games[i].items())
            new_p[i] = (w_i + 1e-3) / (
                denom + 1e-3 / p[i]
            )  # 全勝・全敗で発散しないよう微小な正則化
        scale = math.exp(sum(math.log(v) for v in new_p.values()) / len(new_p))
        new_p = {k: v / scale for k, v in new_p.items()}  # 幾何平均 1 に正規化
        delta = max(abs(new_p[k] - p[k]) for k in names)
        p = new_p
        if delta < tol:
            break
    return {k: math.log(v) for k, v in p.items()}


def bt_win_probability(scores: dict[str, float], a: str, b: str) -> float:
    """log スコアから a が b に勝つ確率。"""
    return 1.0 / (1.0 + math.exp(scores[b] - scores[a]))


def elo(matches: Iterable[Match], k: float = 32.0, initial: float = 1000.0) -> dict[str, float]:
    ratings: dict[str, float] = defaultdict(lambda: initial)
    for m in matches:
        ra, rb = ratings[m.a], ratings[m.b]
        expected_a = 1.0 / (1.0 + 10 ** ((rb - ra) / 400))
        actual_a = 1.0 if m.winner == "a" else 0.0 if m.winner == "b" else 0.5
        ratings[m.a] = ra + k * (actual_a - expected_a)
        ratings[m.b] = rb + k * ((1.0 - actual_a) - (1.0 - expected_a))
    return dict(ratings)


def win_rate(matches: Iterable[Match], a: str, b: str) -> float:
    """a の b に対する勝率(引き分け 0.5)。"""
    total = wins = 0.0
    for m in matches:
        if {m.a, m.b} != {a, b}:
            continue
        total += 1
        if m.winner == "tie":
            wins += 0.5
        elif (m.winner == "a" and m.a == a) or (m.winner == "b" and m.b == a):
            wins += 1
    return wins / total if total else float("nan")
