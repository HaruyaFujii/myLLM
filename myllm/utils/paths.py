"""プロジェクト内のパスと、キャッシュをプロジェクト内に閉じ込める設定。

ユーザーの方針(CLAUDE.md §13):ホームディレクトリや /tmp を汚さない。
matplotlib や Hugging Face のキャッシュは既定でホーム直下に作られるので、
スクリプトの冒頭で `configure_caches()` を呼び、環境変数でプロジェクト内に向ける。
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
CONFIGS_DIR = PROJECT_ROOT / "configs"
TMP_DIR = PROJECT_ROOT / ".tmp"


def configure_caches() -> None:
    """外部ライブラリのキャッシュ先をプロジェクト内に設定する。

    `import matplotlib` や `import datasets` より **前** に呼ぶ必要がある
    (これらは import 時に環境変数を読む)。既に設定済みの環境変数は上書きしない。
    """
    mpl_dir = TMP_DIR / "matplotlib"
    hf_dir = DATA_DIR / ".hf_cache"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    hf_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    os.environ.setdefault("HF_HOME", str(hf_dir))
    # 学習ログを Hugging Face に送らない
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
