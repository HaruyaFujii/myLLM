"""Phase 7 の実験:Judge 同士の一致率(agreement.py)と claude -p バックエンドの出力解釈。"""

from __future__ import annotations

import json
import math
import subprocess

import pytest

from myllm.evaluation.agreement import (
    agreement_rate,
    agreement_report_markdown,
    cohen_kappa,
    decisive_agreement,
    win_rate,
)
from myllm.evaluation.judge.claude_code import ClaudeCodeBackend


def test_agreement_metrics() -> None:
    x = ["a", "b", "tie", "a", "b", "a"]
    assert agreement_rate(x, x) == 1.0 and cohen_kappa(x, x) == pytest.approx(1.0)
    y = ["a", "b", "b", "a", "a", "a"]
    assert agreement_rate(x, y) == pytest.approx(4 / 6)
    # 手計算:p_o = 4/6。x の分布 a 3, b 2, tie 1、y の分布 a 4, b 2, tie 0
    p_e = (3 / 6) * (4 / 6) + (2 / 6) * (2 / 6) + (1 / 6) * 0
    assert cohen_kappa(x, y) == pytest.approx((4 / 6 - p_e) / (1 - p_e))
    rate, n = decisive_agreement(x, y)
    assert n == 5 and rate == pytest.approx(4 / 5)  # tie の 1 ペアを除く 5 ペア中 4 一致
    assert win_rate(x) == pytest.approx((3 + 0.5) / 6)
    # 片方が全部同じ判定なら p_e = 1 で κ は定義できない
    assert math.isnan(cohen_kappa(["b"] * 4, ["b"] * 4))
    with pytest.raises(ValueError):
        agreement_rate(["a"], ["a", "b"])
    with pytest.raises(ValueError):
        agreement_rate(["A"], ["a"])


def test_agreement_report_has_pairwise_rows() -> None:
    md = agreement_report_markdown(
        {"j1": ["a", "b", "tie"], "j2": ["a", "a", "tie"], "j3": ["b", "b", "b"]}
    )
    assert md.count("| j1 |") >= 1 and "| j1 | j2 |" in md and "| j2 | j3 |" in md
    assert "Cohen" in md


def test_claude_code_backend_parses_result(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        out = {"result": '{"winner": "A"}', "total_cost_usd": 0.01, "is_error": False}
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(out), stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    b = ClaudeCodeBackend(model="claude-opus-5", cwd="/")
    assert b.name == "claude-code/claude-opus-5"
    assert b.complete("sys", "user text") == '{"winner": "A"}'
    assert b.calls == 1 and b.cost_usd == pytest.approx(0.01)
    cmd = captured["cmd"]
    assert (
        cmd[:2] == ["claude", "-p"]
        and "--system-prompt" in cmd
        and cmd[cmd.index("--tools") + 1] == ""
    )
    assert captured["kwargs"]["input"] == "user text" and captured["kwargs"]["cwd"] == "/"
    assert "CLAUDECODE" not in captured["kwargs"]["env"]  # 入れ子で呼べるように外す

    def fake_error(cmd, **kwargs):
        out = {"result": "Not logged in", "is_error": True}
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(out), stderr="")

    monkeypatch.setattr(subprocess, "run", fake_error)
    with pytest.raises(RuntimeError, match="Not logged in"):
        b.complete("sys", "u")
