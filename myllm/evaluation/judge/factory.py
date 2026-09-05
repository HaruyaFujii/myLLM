"""Judge バックエンドの生成(設定 configs/eval/*.yaml の judge セクションから)。

eval.py / phase07_judge_agreement.py / phase09_label.py で同じ生成ロジックを使う。
  ollama      : Qwen 27B(無料・無制限。学習中はメモリの都合で動かせない)
  claude      : Anthropic API(従量課金。ANTHROPIC_API_KEY が要る)
  claude-code : claude -p(Claude Code のサブスクリプション。5 時間の利用枠を消費する)
"""

from __future__ import annotations

from pathlib import Path

from myllm.evaluation.judge.base import ChatBackend, LLMJudge
from myllm.evaluation.judge.cache import CachedBackend

JUDGE_KINDS = ("ollama", "claude", "claude-code")


def build_backend(kind: str, jcfg: dict) -> ChatBackend:
    if kind == "ollama":
        from myllm.evaluation.judge.ollama import OllamaBackend

        return OllamaBackend(jcfg["model"])
    if kind == "claude":
        from myllm.evaluation.judge.claude import ClaudeBackend

        return ClaudeBackend(jcfg.get("claude_model"))
    if kind == "claude-code":
        from myllm.evaluation.judge.claude_code import ClaudeCodeBackend

        return ClaudeCodeBackend(jcfg.get("claude_code_model"))
    raise ValueError(f"未知の judge: {kind}(候補: {JUDGE_KINDS})")


def build_judge(kind: str, jcfg: dict, project_root: Path) -> tuple[LLMJudge, ChatBackend]:
    """(キャッシュ付き Judge, 生のバックエンド) を返す。バックエンドは呼び出し回数・推定コストの表示用。"""
    backend = build_backend(kind, jcfg)
    judge = LLMJudge(CachedBackend(backend, project_root / jcfg["cache"]))
    return judge, backend
