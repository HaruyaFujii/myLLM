"""Phase 3:Tokenizer 学習用の日英コーパスを Hugging Face から取得する。

FineWeb-Edu(en)と Wikipedia 日本語版(ja)を streaming で先頭から読み、
目標バイト数に達するまでの文書を data/raw/tokenizer/ に保存する。
各コーパスの文書数・文字数・バイト数と、言語ごとの合計バイト数を表示する。

使い方:
    uv run python scripts/phase03_data.py
    uv run python scripts/phase03_data.py --force   # 再ダウンロード
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.paths import DATA_DIR, configure_caches  # noqa: E402

configure_caches()

from myllm.data.tokenizer_corpus import download_all  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--force", action="store_true", help="既存ファイルがあっても再ダウンロードする"
    )
    args = parser.parse_args()

    dest = DATA_DIR / "raw" / "tokenizer"
    records = download_all(dest, force=args.force)

    print(f"\n{'slug':<20} {'lang':<5} {'n_docs':>10} {'n_chars':>12} {'n_bytes':>12}")
    for record in records:
        print(
            f"{record['slug']:<20} {record['lang']:<5} "
            f"{record['n_docs']:>10,} {record['n_chars']:>12,} {record['n_bytes']:>12,}"
        )

    print()
    totals: dict[str, int] = {}
    for record in records:
        totals[record["lang"]] = totals.get(record["lang"], 0) + record["n_bytes"]
    for lang, total_bytes in totals.items():
        print(f"lang={lang}  total_bytes={total_bytes:,}")


if __name__ == "__main__":
    main()
    # datasets(内部で使う huggingface_hub の xet / pyarrow のバックグラウンドスレッド)が
    # 通常の Python 終了処理(atexit・非デーモンスレッドの join)を止めてしまい、
    # プロセスが終了しないことがある。処理は完了しているので、後始末を待たず即座に終了する。
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
