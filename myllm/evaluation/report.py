"""評価結果を 1 枚の Markdown レポートにまとめる(Phase 7)。"""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    def fmt(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:.4f}" if abs(v) < 100 else f"{v:,.1f}"
        if isinstance(v, int):
            return f"{v:,}"
        return str(v)

    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)


def build_report(run_name: str, sections: list[tuple[str, str]]) -> str:
    parts = [
        f"# 評価レポート — {run_name}",
        f"作成: {datetime.now().isoformat(timespec='minutes')}",
        "",
    ]
    for title, body in sections:
        parts += [f"## {title}", "", body, ""]
    return "\n".join(parts)


def save_report(out_dir: Path, markdown: str, data: dict) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path, json_path = out_dir / "report.md", out_dir / "eval.json"
    md_path.write_text(markdown, encoding="utf-8")
    json_path.write_text(
        json.dumps(_plain(data), ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    return md_path, json_path


def _plain(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return _plain(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_plain(v) for v in obj]
    return obj
