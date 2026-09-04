"""実験記録ディレクトリの管理。

`experiments/<YYYYMMDD>_<name>/` を作り、そこに
  - config.yaml   : 実行に使った設定の完全なコピー
  - metrics.jsonl : 1 行 1 レコードの学習・評価指標(必須キー: step, time)
  - notes.md      : 目的・観察・考察
  - checkpoints/  : モデルと optimizer の状態(git 管理外)
を残す。形式の詳細は experiments/README.md を参照。
"""

from __future__ import annotations

import dataclasses
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

DEFAULT_ROOT = Path("experiments")


class ExperimentDir:
    """1 回の実験に対応するディレクトリ。"""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.config_path = self.path / "config.yaml"
        self.metrics_path = self.path / "metrics.jsonl"
        self.notes_path = self.path / "notes.md"
        self.checkpoints_dir = self.path / "checkpoints"

    # --- 生成 / 取得 -------------------------------------------------------

    @classmethod
    def create(
        cls,
        name: str,
        root: Path | str = DEFAULT_ROOT,
        date: str | None = None,
    ) -> ExperimentDir:
        """`<root>/<date>_<name>/` を新規作成する。同名があれば `_2`, `_3` を付ける。"""
        root = Path(root)
        date = date or datetime.now().strftime("%Y%m%d")
        path = root / f"{date}_{name}"
        suffix = 2
        while path.exists():
            path = root / f"{date}_{name}_{suffix}"
            suffix += 1
        path.mkdir(parents=True)
        return cls(path)

    @classmethod
    def open(cls, path: Path | str) -> ExperimentDir:
        """既存の実験ディレクトリを開く。"""
        path = Path(path)
        if not path.is_dir():
            raise FileNotFoundError(f"実験ディレクトリがありません: {path}")
        return cls(path)

    # --- config ----------------------------------------------------------

    def save_config(self, config: Any) -> None:
        """dataclass / dict を YAML として保存する。"""
        with self.config_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(_to_plain(config), f, allow_unicode=True, sort_keys=False)

    def load_config(self) -> dict[str, Any]:
        with self.config_path.open(encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    # --- metrics ---------------------------------------------------------

    def log_metrics(self, step: int, **values: Any) -> None:
        """1 レコードを metrics.jsonl に追記する。time は UTC の ISO 8601。"""
        record = {
            "step": int(step),
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            **{k: _to_plain(v) for k, v in values.items()},
        }
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def read_metrics(self) -> list[dict[str, Any]]:
        if not self.metrics_path.exists():
            return []
        with self.metrics_path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    # --- notes -----------------------------------------------------------

    def append_notes(self, text: str) -> None:
        with self.notes_path.open("a", encoding="utf-8") as f:
            f.write(text.rstrip() + "\n\n")

    def __repr__(self) -> str:
        return f"ExperimentDir({self.path})"


def _to_plain(obj: Any) -> Any:
    """YAML / JSON に安全に書ける素の型へ変換する。"""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _to_plain(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_to_plain(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj
