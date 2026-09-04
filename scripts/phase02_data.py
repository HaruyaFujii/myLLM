"""Phase 2:文字レベル言語モデル用の日英コーパスを取得・整形する。

TinyShakespeare(en)と青空文庫の日本語作品 3 件(ja)を data/raw/char/ に保存し、
各コーパスの文字数・バイト数、そして言語ごとの総文字数・ユニーク文字数(語彙サイズ)を表示する。

使い方:
    uv run python scripts/phase02_data.py
    uv run python scripts/phase02_data.py --force   # 再ダウンロード
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.paths import DATA_DIR, configure_caches  # noqa: E402

configure_caches()

from myllm.data.char_corpus import download_all, load_corpus  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--force", action="store_true", help="既存ファイルがあっても再ダウンロードする"
    )
    args = parser.parse_args()

    dest = DATA_DIR / "raw" / "char"
    records = download_all(dest, force=args.force)

    print(f"\n{'slug':<20} {'lang':<5} {'title':<20} {'n_chars':>10} {'n_bytes':>10}")
    for record in records:
        print(
            f"{record['slug']:<20} {record['lang']:<5} {record['title']:<20} "
            f"{record['n_chars']:>10,} {record['n_bytes']:>10,}"
        )

    print()
    for lang in ("en", "ja"):
        text = load_corpus(dest, (lang,))
        vocab_size = len(set(text))
        print(f"lang={lang}  total_chars={len(text):,}  vocab_size={vocab_size:,}")


if __name__ == "__main__":
    main()
