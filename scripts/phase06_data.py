"""Phase 6:事前学習 v1.0 用データパイプライン(download → clean → dedup → tokenize)。

FineWeb-Edu(en)と Wikipedia 日本語版(ja)を取得し、クリーニング(`myllm.data.clean`)・
重複除去(`myllm.data.dedup`)・トークン化(`myllm.data.tokenize`)を経て
data/processed/v1_0/ に uint16 の .bin(train/val)を作る。段階ごとに実行でき、
前段の出力ファイルが残っていれば途中から再開できる。

各段階の入出力:
    data/raw/pretrain_v10/<slug>.jsonl          (download)
    data/processed/v1_0/clean/<slug>.jsonl      (clean、{"id","text"} のみ採用文書)
    data/processed/v1_0/dedup/<slug>.jsonl      (dedup)
    data/processed/v1_0/<slug>_{train,val}.bin  (tokenize)
    data/processed/v1_0/pipeline_stats.json     (全段階の統計。既存の内容にマージして保存)

`--limit-docs` を指定すると dry run になり、raw/processed の出力先がそれぞれ
`pretrain_v10_dry` / `v1_0_dry` に切り替わる(本番の出力と衝突しないため)。
clean 段階は raw JSONL の先頭 N 文書だけを読む(download 自体には効かない。
download の量を絞りたい場合は `--download-limit-bytes` を使う)。

使い方:
    uv run python scripts/phase06_data.py --stage all
    uv run python scripts/phase06_data.py --stage download
    uv run python scripts/phase06_data.py --stage clean
    uv run python scripts/phase06_data.py --stage dedup
    uv run python scripts/phase06_data.py --stage tokenize
    uv run python scripts/phase06_data.py --stage all --limit-docs 3000                 # dry run
    uv run python scripts/phase06_data.py --stage all --skip-dedup                      # dedup を飛ばす
    uv run python scripts/phase06_data.py --stage all --limit-docs 3000 \\
        --download-limit-bytes 20000000                                                 # 軽量な dry run
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections import Counter, deque
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.paths import DATA_DIR, configure_caches  # noqa: E402

configure_caches()

from myllm.data import pretrain_corpus  # noqa: E402
from myllm.data.clean import (  # noqa: E402
    EN_CONFIG,
    JA_CONFIG,
    CleanConfig,
    clean_documents,
    summarize,
)
from myllm.data.dedup import deduplicate  # noqa: E402
from myllm.data.hf_corpus import download_specs  # noqa: E402
from myllm.data.tokenize import tokenize_jsonl_to_bin  # noqa: E402

_PROGRESS_EVERY = 10_000
_STAGES = ("download", "clean", "dedup", "tokenize")


def _clean_config(lang: str) -> CleanConfig:
    return EN_CONFIG if lang == "en" else JA_CONFIG


def _iter_id_text(path: Path, limit_docs: int | None) -> Iterator[tuple[str, str]]:
    """JSONL を 1 行ずつ読み (id, text) を返す。全体をメモリに載せない。

    limit_docs を指定した場合、先頭 limit_docs 行を読んだ時点で打ち切る
    (dry run 用。読み飛ばした行のパースはしない)。
    """
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit_docs is not None and i >= limit_docs:
                return
            line = line.strip()
            if not line:
                continue
            doc = json.loads(line)
            yield doc["id"], doc["text"]


def _progress(stage: str, slug: str, n: int, t0: float) -> None:
    elapsed = time.perf_counter() - t0
    rate = n / elapsed if elapsed > 0 else 0.0
    print(f"  [{stage}:{slug}] {n:,} docs, {elapsed:.0f}s, {rate:.1f} docs/s")


def _load_stats(path: Path) -> dict[str, Any]:
    """既存の pipeline_stats.json を読む(無ければ空 dict)。"""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _save_stats(path: Path, stats: dict[str, Any]) -> None:
    """pipeline_stats.json に書く(段階名 -> slug -> 統計 の入れ子。既存の内容にマージ済み)。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _run_download(raw_dir: Path, force: bool, download_limit_bytes: int | None) -> dict[str, Any]:
    """V10_SPECS を取得して raw_dir に保存する。

    download_limit_bytes を指定した場合、各 spec の target_bytes をそれと spec 本来の値の
    小さい方に差し替えてから取得する(dry run で数十 MB だけ落とすため)。
    """
    print(f"\n=== download stage -> {raw_dir} ===")
    t0 = time.perf_counter()
    if download_limit_bytes is not None:
        specs = [
            replace(spec, target_bytes=min(spec.target_bytes, download_limit_bytes))
            for spec in pretrain_corpus.V10_SPECS
        ]
        records = download_specs(specs, raw_dir, force=force)
    else:
        records = pretrain_corpus.download_v10(raw_dir, force=force)
    stage_stats: dict[str, Any] = {r["slug"]: r for r in records}
    stage_stats["_stage_seconds"] = round(time.perf_counter() - t0, 1)
    print(f"[download] 完了 {stage_stats['_stage_seconds']:.1f}s")
    return stage_stats


def _run_clean_stage(raw_dir: Path, clean_dir: Path, limit_docs: int | None) -> dict[str, Any]:
    """raw JSONL を clean_documents に通し、採用文書だけを {"id","text"} で clean_dir に書く。"""
    print(f"\n=== clean stage: {raw_dir} -> {clean_dir} ===")
    clean_dir.mkdir(parents=True, exist_ok=True)
    stage_stats: dict[str, Any] = {}
    t_stage0 = time.perf_counter()

    for spec in pretrain_corpus.V10_SPECS:
        raw_path = raw_dir / f"{spec.slug}.jsonl"
        if not raw_path.exists():
            raise FileNotFoundError(
                f"{raw_path} が見つかりません。先に --stage download を実行してください。"
            )
        out_path = clean_dir / f"{spec.slug}.jsonl"
        id_queue: deque[str] = deque()

        def _texts(path: Path = raw_path, q: deque[str] = id_queue) -> Iterator[str]:
            for doc_id, text in _iter_id_text(path, limit_docs):
                q.append(doc_id)
                yield text

        reasons: list[str] = []
        n_kept = 0
        t0 = time.perf_counter()
        with out_path.open("w", encoding="utf-8") as fout:
            for text, reason in clean_documents(_texts(), _clean_config(spec.lang)):
                doc_id = id_queue.popleft()
                reasons.append(reason)
                if text is not None:
                    fout.write(json.dumps({"id": doc_id, "text": text}, ensure_ascii=False) + "\n")
                    n_kept += 1
                if len(reasons) % _PROGRESS_EVERY == 0:
                    _progress("clean", spec.slug, len(reasons), t0)

        elapsed = time.perf_counter() - t0
        print(
            f"[clean:{spec.slug}] n_in={len(reasons):,} n_kept={n_kept:,} "
            f"({n_kept / max(len(reasons), 1):.1%}) {elapsed:.1f}s"
        )
        print(summarize(reasons))
        stage_stats[spec.slug] = {
            "n_in": len(reasons),
            "n_kept": n_kept,
            "reasons": dict(Counter(reasons)),
            "seconds": round(elapsed, 1),
        }

    stage_stats["_stage_seconds"] = round(time.perf_counter() - t_stage0, 1)
    return stage_stats


def _run_dedup_stage(
    clean_dir: Path, dedup_dir: Path, skip_dedup: bool, limit_docs: int | None
) -> dict[str, Any]:
    """clean JSONL を deduplicate に通し、新規文書だけを dedup_dir に書く。

    skip_dedup=True の場合、deduplicate を呼ばず clean の出力をそのままコピーする
    (配布元で重複除去済みのコーパス向け)。
    """
    print(f"\n=== dedup stage: {clean_dir} -> {dedup_dir} (skip={skip_dedup}) ===")
    dedup_dir.mkdir(parents=True, exist_ok=True)
    stage_stats: dict[str, Any] = {}
    t_stage0 = time.perf_counter()

    for spec in pretrain_corpus.V10_SPECS:
        clean_path = clean_dir / f"{spec.slug}.jsonl"
        if not clean_path.exists():
            raise FileNotFoundError(
                f"{clean_path} が見つかりません。先に --stage clean を実行してください。"
            )
        out_path = dedup_dir / f"{spec.slug}.jsonl"

        if skip_dedup:
            t0 = time.perf_counter()
            shutil.copyfile(clean_path, out_path)
            n_lines = sum(1 for line in out_path.open(encoding="utf-8") if line.strip())
            elapsed = time.perf_counter() - t0
            print(f"[dedup:{spec.slug}] skip-dedup によりコピーのみ n={n_lines:,} {elapsed:.1f}s")
            stage_stats[spec.slug] = {
                "skipped": True,
                "n_in": n_lines,
                "kept": n_lines,
                "exact_dup": 0,
                "near_dup": 0,
                "seconds": round(elapsed, 1),
            }
            continue

        id_queue: deque[str] = deque()

        def _texts(path: Path = clean_path, q: deque[str] = id_queue) -> Iterator[str]:
            for doc_id, text in _iter_id_text(path, limit_docs):
                q.append(doc_id)
                yield text

        reasons: list[str] = []
        t0 = time.perf_counter()
        with out_path.open("w", encoding="utf-8") as fout:
            for text, reason in deduplicate(_texts()):
                doc_id = id_queue.popleft()
                reasons.append(reason)
                if text is not None:
                    fout.write(json.dumps({"id": doc_id, "text": text}, ensure_ascii=False) + "\n")
                if len(reasons) % _PROGRESS_EVERY == 0:
                    _progress("dedup", spec.slug, len(reasons), t0)

        elapsed = time.perf_counter() - t0
        counts = Counter(reasons)
        print(
            f"[dedup:{spec.slug}] n_in={len(reasons):,} kept={counts['kept']:,} "
            f"exact_dup={counts['exact_dup']:,} near_dup={counts['near_dup']:,} {elapsed:.1f}s"
        )
        stage_stats[spec.slug] = {
            "skipped": False,
            "n_in": len(reasons),
            "kept": counts["kept"],
            "exact_dup": counts["exact_dup"],
            "near_dup": counts["near_dup"],
            "seconds": round(elapsed, 1),
        }

    stage_stats["_stage_seconds"] = round(time.perf_counter() - t_stage0, 1)
    return stage_stats


def _run_tokenize_stage(dedup_dir: Path, out_dir: Path, tokenizer_path: Path) -> dict[str, Any]:
    """dedup JSONL を tokenize_jsonl_to_bin で out_dir/<slug>_{train,val}.bin に変換する。"""
    print(f"\n=== tokenize stage: {dedup_dir} -> {out_dir} ===")
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_stats: dict[str, Any] = {}
    t_stage0 = time.perf_counter()

    for spec in pretrain_corpus.V10_SPECS:
        jsonl_path = dedup_dir / f"{spec.slug}.jsonl"
        if not jsonl_path.exists():
            raise FileNotFoundError(
                f"{jsonl_path} が見つかりません。先に --stage dedup を実行してください。"
            )
        print(f"[tokenize] {spec.slug} <- {jsonl_path}")
        stats = tokenize_jsonl_to_bin(
            jsonl_path=jsonl_path,
            out_dir=out_dir,
            tokenizer_path=tokenizer_path,
            val_fraction=0.01,
        )
        print(
            f"[tokenize:{spec.slug}] n_docs={stats['n_docs']:,} "
            f"tokens(train+val)={stats['n_tokens_train'] + stats['n_tokens_val']:,} "
            f"{stats['seconds']:.1f}s"
        )
        stage_stats[spec.slug] = stats

    stage_stats["_stage_seconds"] = round(time.perf_counter() - t_stage0, 1)
    return stage_stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--stage",
        choices=("all", *_STAGES),
        default="all",
        help="実行する段階(既定は全段階)",
    )
    parser.add_argument(
        "--force", action="store_true", help="download 段階で既存ファイルがあっても再取得する"
    )
    parser.add_argument(
        "--skip-dedup",
        action="store_true",
        help="dedup 段階を飛ばし、clean の出力をそのままコピーする",
    )
    parser.add_argument(
        "--limit-docs",
        type=int,
        default=None,
        help="dry run:各 slug の先頭 N 文書だけを処理する(download には効かない)。"
        "指定すると出力先が *_dry ディレクトリに切り替わる",
    )
    parser.add_argument(
        "--download-limit-bytes",
        type=int,
        default=None,
        help="dry run 用に download 段階の target_bytes を上書きする(既定 None = spec のまま)",
    )
    args = parser.parse_args()

    is_dry = args.limit_docs is not None
    raw_dir = DATA_DIR / "raw" / ("pretrain_v10_dry" if is_dry else "pretrain_v10")
    processed_base = DATA_DIR / "processed" / ("v1_0_dry" if is_dry else "v1_0")
    clean_dir = processed_base / "clean"
    dedup_dir = processed_base / "dedup"
    stats_path = processed_base / "pipeline_stats.json"
    tokenizer_path = DATA_DIR / "tokenizer" / "myllm-32k.json"

    stages_to_run = list(_STAGES) if args.stage == "all" else [args.stage]
    print(f"実行段階: {stages_to_run}  dry_run={is_dry}")
    if is_dry:
        print(f"  raw_dir={raw_dir}  processed_base={processed_base}  limit_docs={args.limit_docs}")

    stats = _load_stats(stats_path)
    t_total0 = time.perf_counter()

    if "download" in stages_to_run:
        stats["download"] = _run_download(raw_dir, args.force, args.download_limit_bytes)
        _save_stats(stats_path, stats)

    if "clean" in stages_to_run:
        stats["clean"] = _run_clean_stage(raw_dir, clean_dir, args.limit_docs)
        _save_stats(stats_path, stats)

    if "dedup" in stages_to_run:
        stats["dedup"] = _run_dedup_stage(clean_dir, dedup_dir, args.skip_dedup, args.limit_docs)
        _save_stats(stats_path, stats)

    if "tokenize" in stages_to_run:
        stats["tokenize"] = _run_tokenize_stage(dedup_dir, processed_base, tokenizer_path)
        _save_stats(stats_path, stats)

    total_sec = time.perf_counter() - t_total0
    print(f"\n=== 完了: {stages_to_run}  合計 {total_sec:.1f}s ===")
    print(f"統計: {stats_path}")


if __name__ == "__main__":
    main()
    # datasets(内部で使う huggingface_hub の xet / pyarrow のバックグラウンドスレッド)が
    # 通常の Python 終了処理(atexit・非デーモンスレッドの join)を止めてしまい、
    # プロセスが終了しないことがある。処理は完了しているので、後始末を待たず即座に終了する。
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
