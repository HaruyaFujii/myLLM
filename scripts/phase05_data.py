"""Phase 5:事前学習 v0.1 用の日英コーパスを取得し、Tokenizer で bin 化する。

TinyStories(en)と Wikipedia 日本語版(ja)を streaming で取得して
data/raw/pretrain_v01/ に保存したのち、`myllm.data.tokenize.tokenize_jsonl_to_bin` で
data/processed/v0_1/ に uint16 の .bin(train/val)へトークン化する。

`myllm/data/tokenize.py` は別担当が並行して実装しているため、import に失敗する場合は
1 分待って最大 10 回まで再試行する。

使い方:
    uv run python scripts/phase05_data.py
    uv run python scripts/phase05_data.py --force            # 再ダウンロード
    uv run python scripts/phase05_data.py --skip-tokenize     # 取得のみ行う
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.paths import DATA_DIR, configure_caches  # noqa: E402

configure_caches()

from myllm.data import pretrain_corpus  # noqa: E402

_TOKENIZE_MAX_RETRIES = 10
_TOKENIZE_WAIT_SEC = 60.0


def _import_tokenize_jsonl_to_bin(
    max_retries: int = _TOKENIZE_MAX_RETRIES, wait_sec: float = _TOKENIZE_WAIT_SEC
):
    """myllm.data.tokenize.tokenize_jsonl_to_bin を import する。

    myllm/data/tokenize.py は別担当者が並行して実装しているため、まだ存在しない、または
    import に失敗することがある。1 分待って最大 max_retries 回まで再試行する。
    それでも失敗した場合はエラーを表示して終了コード 1 で終了する。
    """
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        importlib.invalidate_caches()
        try:
            module = importlib.import_module("myllm.data.tokenize")
            return module.tokenize_jsonl_to_bin
        except Exception as exc:  # noqa: BLE001 — import 由来の様々な例外をまとめて再試行する
            last_error = exc
            print(f"[wait {attempt}/{max_retries}] myllm.data.tokenize の import に失敗: {exc}")
            if attempt < max_retries:
                time.sleep(wait_sec)

    print(
        f"エラー: myllm.data.tokenize の import に {max_retries} 回失敗しました。"
        f"詳細: {last_error}",
        file=sys.stderr,
    )
    sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--force", action="store_true", help="既存ファイルがあっても再ダウンロードする"
    )
    parser.add_argument(
        "--skip-tokenize", action="store_true", help="トークン化(bin 変換)の段階を飛ばす"
    )
    args = parser.parse_args()

    raw_dest = DATA_DIR / "raw" / "pretrain_v01"
    t0 = time.perf_counter()
    records = pretrain_corpus.download_all(raw_dest, force=args.force)
    fetch_sec = time.perf_counter() - t0

    print(f"\n{'slug':<20} {'lang':<5} {'n_docs':>10} {'n_chars':>14} {'n_bytes':>14}")
    for record in records:
        print(
            f"{record['slug']:<20} {record['lang']:<5} "
            f"{record['n_docs']:>10,} {record['n_chars']:>14,} {record['n_bytes']:>14,}"
        )
    print(f"\n取得 所要時間: {fetch_sec:.1f}s")

    if args.skip_tokenize:
        print("\n--skip-tokenize のため、トークン化は行いません。")
        return

    tokenize_jsonl_to_bin = _import_tokenize_jsonl_to_bin()

    out_dir = DATA_DIR / "processed" / "v0_1"
    tokenizer_path = DATA_DIR / "tokenizer" / "myllm-32k.json"

    stats_list: list[dict] = []
    t0 = time.perf_counter()
    for record in records:
        jsonl_path = raw_dest / f"{record['slug']}.jsonl"
        print(f"\n[tokenize] {record['slug']} <- {jsonl_path}")
        stats = tokenize_jsonl_to_bin(
            jsonl_path=jsonl_path,
            out_dir=out_dir,
            tokenizer_path=tokenizer_path,
            val_fraction=0.01,
        )
        stats_list.append(stats)
    tokenize_sec = time.perf_counter() - t0

    print(f"\n{'slug':<20} {'n_tokens_train':>16} {'n_tokens_val':>14} {'bytes/token':>12}")
    total_tokens = 0
    for stats in stats_list:
        print(
            f"{stats['slug']:<20} {stats['n_tokens_train']:>16,} "
            f"{stats['n_tokens_val']:>14,} {stats['bytes_per_token']:>12.3f}"
        )
        total_tokens += stats["n_tokens_train"] + stats["n_tokens_val"]

    print(f"\n合計トークン数(train+val): {total_tokens:,}")
    print(f"トークン化 所要時間: {tokenize_sec:.1f}s")


if __name__ == "__main__":
    main()
    # datasets(内部で使う huggingface_hub の xet / pyarrow のバックグラウンドスレッド)が
    # 通常の Python 終了処理(atexit・非デーモンスレッドの join)を止めてしまい、
    # プロセスが終了しないことがある。処理は完了しているので、後始末を待たず即座に終了する。
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
