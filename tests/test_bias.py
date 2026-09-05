"""Phase 7 の実験:Judge の位置バイアス・長さバイアスの集計(myllm/evaluation/bias.py)。"""

from __future__ import annotations

import math

import pytest

from myllm.evaluation.bias import (
    PairRecord,
    bias_report_markdown,
    group_by_rival,
    length_stats,
    position_stats,
    spearman,
)
from myllm.evaluation.judge.base import Preference
from myllm.evaluation.judge.debias import PairVerdict


def make_pair(
    first: str, second: str, a: str = "aaaa", b: str = "bb", rival: str = "r"
) -> PairRecord:
    final = first if first == second else "tie"
    verdict = PairVerdict(
        Preference(first, 0.9, "f"), Preference(second, 0.8, "s"), Preference(final, 0.85, "x")
    )
    return PairRecord.from_verdict("p", "prompt", "me", rival, a, b, verdict)


def test_pair_record_roundtrip_and_final() -> None:
    p = make_pair("a", "b")
    assert p.final == "tie" and p.len_a == 4 and p.len_b == 2
    assert PairRecord.from_dict(p.to_dict()) == p
    assert list(group_by_rival([p, make_pair("a", "a", rival="s")])) == ["r", "s"]


def test_position_stats_unbiased_judge_gives_exactly_half() -> None:
    # 位置に依存しない Judge:2 回の判定が常に一致。実力差(a が 3 勝 1 敗)があっても先頭有利率は 50%
    pairs = [make_pair("a", "a")] * 3 + [make_pair("b", "b")]
    s = position_stats(pairs)
    assert s["first_slot_win_rate"] == pytest.approx(0.5)
    assert s["first_slot_advantage"] == pytest.approx(0.0)
    assert s["disagreement_rate"] == 0.0
    assert s["win_rate_first_only"] == s["win_rate_second_only"] == s["win_rate_debiased"] == 0.75


def test_position_stats_detects_first_slot_preference() -> None:
    # 常に先頭を選ぶ Judge:順序 1 では a、順序 2 では b が勝つ
    pairs = [make_pair("a", "b")] * 4
    s = position_stats(pairs)
    assert s["first_slot_win_rate"] == pytest.approx(1.0)
    assert s["disagreement_rate"] == 1.0
    assert s["disagreement_patterns"] == {"a->b": 4}
    # スワップなし(順序 1 だけ)なら a の全勝に見え、スワップすると全部引き分け
    assert s["win_rate_first_only"] == 1.0
    assert s["win_rate_second_only"] == 0.0
    assert s["win_rate_debiased"] == 0.5
    # v0.2 で観測したパターン:a が先頭なら tie、b が先頭なら b → 先頭にわずかに甘い
    s2 = position_stats([make_pair("tie", "b")] + [make_pair("b", "b")] * 3)
    assert s2["first_slot_win_rate"] == pytest.approx((0.5 + 4 * 1.0) / 8)
    assert s2["tie_rate_first"] == 0.25 and s2["tie_rate_second"] == 0.0


def test_length_stats_and_spearman() -> None:
    # 長い方が常に勝つ Judge
    pairs = [
        make_pair("a", "a", a="x" * 10, b="y" * 2),
        make_pair("b", "b", a="x" * 3, b="y" * 8),
        make_pair("a", "a", a="x" * 7, b="y" * 5),
        make_pair("tie", "tie", a="x" * 4, b="y" * 4),
    ]
    s = length_stats(pairs)
    assert s["longer_win_rate"] == 1.0 and s["n_decisive_unequal"] == 3
    assert s["win_rate_a_when_longer"] == 1.0 and s["win_rate_a_when_shorter"] == 0.0
    # 結果に同順位(a の勝ち 2 回)があるので 1.0 にはならないが、強い正の相関
    assert s["spearman_len_diff_vs_outcome"] > 0.9
    assert s["mean_len_a"] == 6.0 and s["mean_len_b"] == 4.75
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 1, 2, 2], [1, 2, 1, 2]) == pytest.approx(0.0)  # 同順位は平均順位
    assert math.isnan(spearman([1, 1, 1], [1, 2, 3]))  # 定数


def test_bias_report_markdown_has_one_table_per_rival() -> None:
    pairs = [make_pair("a", "a", rival="r1"), make_pair("b", "b", rival="r2")]
    md = bias_report_markdown(pairs)
    assert md.count("| 指標 | 値 |") == 2
    assert "b = r1" in md and "b = r2" in md
    assert "先頭有利率" in md and "Spearman" in md
    assert bias_report_markdown([]) == "(ペアなし)"
