"""Phase 8:Instruction Tuning 用の公開 SFT データを取得し、統一形式の JSONL にする。

`myllm.data.sft_corpus` の SPECS(en_smoltalk / en_oasst2 / ja_oasst2 / ja_dolly)を
streaming で取得し、data/raw/sft/<slug>.jsonl と manifest.json に保存する。
申請制・再配布制限のあるデータ(ichikara-instruction など)は対象に含めない。

使い方:
    uv run python scripts/phase08_data.py
    uv run python scripts/phase08_data.py --force     # 再ダウンロード
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.paths import DATA_DIR, configure_caches  # noqa: E402

configure_caches()

from myllm.data import sft_corpus  # noqa: E402


def _mean_turns(jsonl_path: Path) -> float:
    """jsonl_path の各会話について messages の件数(ターン数)の平均を計算する。"""
    n_conv = 0
    total_turns = 0
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            total_turns += len(record["messages"])
            n_conv += 1
    return total_turns / n_conv if n_conv else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--force", action="store_true", help="既存ファイルがあっても再ダウンロードする"
    )
    args = parser.parse_args()

    raw_dest = DATA_DIR / "raw" / "sft"
    t0 = time.perf_counter()
    records = sft_corpus.download_all(raw_dest, force=args.force)
    fetch_sec = time.perf_counter() - t0

    print(f"\n{'slug':<14} {'lang':<5} {'n_conversations':>16} {'avg_turns':>10} {'avg_chars':>10}")
    for record in records:
        n_conv = record["n_conversations"]
        avg_chars = record["n_chars"] / n_conv if n_conv else 0.0
        avg_turns = _mean_turns(raw_dest / f"{record['slug']}.jsonl")
        print(
            f"{record['slug']:<14} {record['lang']:<5} {n_conv:>16,} "
            f"{avg_turns:>10.2f} {avg_chars:>10.1f}"
        )

    fetched_slugs = {r["slug"] for r in records}
    skipped = [s.slug for s in sft_corpus.SPECS if s.slug not in fetched_slugs]
    if skipped:
        print(f"\n取得できなかった(スキップした)データセット: {', '.join(skipped)}")

    print(f"\n所要時間: {fetch_sec:.1f}s")


if __name__ == "__main__":
    main()
    # datasets(内部で使う huggingface_hub の xet / pyarrow のバックグラウンドスレッド)が
    # 通常の Python 終了処理(atexit・非デーモンスレッドの join)を止めてしまい、
    # プロセスが終了しないことがある。処理は完了しているので、後始末を待たず即座に終了する。
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
