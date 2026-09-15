"""Phase 10:検証可能タスクの生成器と思考タグの形式。"""

from __future__ import annotations

import re

import numpy as np
import pytest

from myllm.posttrain.format import ParsedResponse, format_reward, parse, render
from myllm.posttrain.tasks import arithmetic, counting, logic, sorting
from myllm.posttrain.tasks.base import ReasoningTask, normalize_answer, verify_exact
from myllm.tokenizer.special import THINK_END, THINK_START

MODULES = [arithmetic, counting, sorting, logic]


@pytest.mark.parametrize("mod", MODULES, ids=lambda m: m.__name__.split(".")[-1])
@pytest.mark.parametrize("lang", ["en", "ja"])
def test_generated_tasks_are_wellformed_and_reproducible(mod, lang) -> None:
    tasks = mod.generate(40, np.random.default_rng(0), lang)
    assert len(tasks) == 40
    assert len({t.id for t in tasks}) == 40
    for t in tasks:
        assert t.lang == lang and t.prompt.strip() and t.answer.strip() and t.thought.strip()
        assert ReasoningTask.from_dict(t.to_dict()) == t
        # **答えが思考過程の中に現れる**(手順が結論につながっている)
        assert normalize_answer(t.answer) in normalize_answer(t.thought), (t.id, t.thought)
    # seed が同じなら同じ問題(再現性)
    again = mod.generate(40, np.random.default_rng(0), lang)
    assert [t.prompt for t in again] == [t.prompt for t in tasks]
    assert [t.prompt for t in mod.generate(40, np.random.default_rng(1), lang)] != [
        t.prompt for t in tasks
    ]


def test_arithmetic_answers_are_correct() -> None:
    """生成した答えが実際に正しい(テンプレートの取り違えを防ぐ)。"""
    for lang in ("en", "ja"):
        for t in arithmetic.generate(200, np.random.default_rng(2), lang):
            a, b, op = t.meta["a"], t.meta["b"], t.meta["op"]
            expected = {"+": a + b, "-": a - b, "*": a * b}[op]
            assert int(t.answer) == expected, t.id
            assert expected >= 0  # 負の数は出さない


def test_counting_and_sorting_answers_are_correct() -> None:
    for lang in ("en", "ja"):
        for t in sorting.generate(100, np.random.default_rng(3), lang):
            if t.meta["kind"] in ("asc", "desc"):
                vals = [int(v) for v in t.answer.split(",")]
                assert vals == sorted(vals, reverse=t.meta["kind"] == "desc")
                assert len(vals) == t.meta["n"]
            else:
                assert t.answer.isdigit()
        for t in counting.generate(100, np.random.default_rng(3), lang):
            assert t.answer.isdigit() and int(t.answer) >= 0


def test_normalize_and_verify() -> None:
    assert normalize_answer("６８。") == "68"
    assert normalize_answer(" 1,035 ") == "1035"
    assert verify_exact("68", "６８") and verify_exact("答え", "答え")
    assert not verify_exact("69", "68")


def test_think_tag_roundtrip_and_format_reward() -> None:
    text = render("1 + 1 = 2", "2")
    assert text == f"{THINK_START}1 + 1 = 2{THINK_END}2"
    p = parse(text)
    assert p == ParsedResponse("1 + 1 = 2", "2", True)
    assert format_reward(text) == 1.0

    # 閉じタグだけ → 回答は取れるが形式違反
    broken = f"thinking hard{THINK_END}42"
    assert parse(broken).answer == "42" and not parse(broken).well_formed
    assert format_reward(broken) == 0.5

    # タグなし → 全体が回答、形式違反
    assert parse("just 42").answer == "just 42"
    assert format_reward("just 42") == 0.5

    # 回答が空 → 報酬ゼロ
    assert format_reward(f"{THINK_START}thinking{THINK_END}") == 0.0
    assert format_reward("") == 0.0

    # タグの前に文字がある → 形式違反(思考から始めるべき)
    assert not parse(f"hello{THINK_START}t{THINK_END}a").well_formed


def test_subtraction_thought_shows_borrow_and_is_consistent() -> None:
    """引き算の手順:繰り下がりの有無で分岐し、途中の式がすべて正しい。"""
    from myllm.posttrain.tasks.arithmetic import _thought_sub

    assert _thought_sub(43, 28, "en") == (
        "Ones: 3 < 8, so borrow 10: 13 - 8 = 5. Rest: 30 - 20 = 10. Total: 10 + 5 = 15."
    )
    assert (
        _thought_sub(34, 12, "ja") == "一の位: 4 - 2 = 2。 残り: 30 - 10 = 20。 合計: 20 + 2 = 22。"
    )
    # 途中式「x op y = z」がすべて成り立つ
    for a in range(1, 100):
        for b in range(1, a + 1):
            for x, op, y, z in re.findall(r"(\d+) ([-+]) (\d+) = (\d+)", _thought_sub(a, b, "en")):
                assert eval(f"{x}{op}{y}") == int(z), (a, b)
