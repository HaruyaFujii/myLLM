"""Tokenizer 学習用の日英コーパスを Hugging Face から取得する。

対象は 2 件:
  - FineWeb-Edu(en):教育的な品質でフィルタされた英語 Web テキスト
  - Wikipedia 日本語版(ja):百科事典記事

いずれも `datasets.load_dataset(..., streaming=True)` で先頭から文書を読み進め、
UTF-8 バイト数の累計が `target_bytes` に達した時点でイテレーションを打ち切る
(FineWeb-Edu の `sample-10BT` は数十 GB あるため、全量を読みに行ってはいけない)。

`download_all()` は取得結果を `<slug>.jsonl`(1 行 1 文書、`{"id": ..., "text": ...}`)と
`manifest.json` に保存し、`load_texts()` / `load_corpus_text()` は manifest を読んで
文書を取り出す。

呼び出し側は **`import datasets` より前に**
`from myllm.utils.paths import configure_caches; configure_caches()` を呼ぶこと。
Hugging Face のキャッシュ先(`HF_HOME`)をプロジェクト内(`data/.hf_cache`)に向けるための
環境変数は import 時に読まれるため、`datasets` を import する前に設定が必要。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import datasets

_MAX_RETRIES = 3
_PROGRESS_EVERY = 1_000


@dataclass(frozen=True)
class HFCorpusSpec:
    """Hugging Face Hub 上の 1 データセットから取得するコーパスのメタデータ。"""

    slug: str  # ファイル名に使う識別子。例 "en_fineweb_edu"
    lang: str  # "en" | "ja"
    hf_path: str  # datasets.load_dataset に渡すリポジトリ ID
    hf_name: str  # データセットの config 名(サブセット)
    split: str  # "train" など
    target_bytes: int  # 取得を打ち切る UTF-8 バイト数の目標
    min_chars: int  # これより短い文書は捨てる
    license: str
    url: str  # データセットの Hub URL


SPECS: list[HFCorpusSpec] = [
    HFCorpusSpec(
        slug="en_fineweb_edu",
        lang="en",
        hf_path="HuggingFaceFW/fineweb-edu",
        hf_name="sample-10BT",
        split="train",
        target_bytes=12_000_000,
        min_chars=200,
        license="ODC-By 1.0 (FineWeb-Edu)",
        url="https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
    ),
    HFCorpusSpec(
        slug="ja_wikipedia",
        lang="ja",
        hf_path="wikimedia/wikipedia",
        hf_name="20231101.ja",
        split="train",
        target_bytes=3_000_000,
        min_chars=300,
        license="CC BY-SA 4.0 / GFDL (Wikipedia)",
        url="https://huggingface.co/datasets/wikimedia/wikipedia",
    ),
]


def _normalize_newlines(text: str) -> str:
    """CRLF / CR を LF に統一する。"""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _collect_documents(
    spec: HFCorpusSpec, iterator: Iterator[dict[str, Any]]
) -> list[dict[str, str]]:
    """イテレータから target_bytes に達するまで文書を集める(1 回の試行分)。"""
    docs: list[dict[str, str]] = []
    total_bytes = 0
    n_seen = 0

    for example in iterator:
        n_seen += 1
        raw_text = example.get("text")
        if raw_text:
            text = _normalize_newlines(str(raw_text)).strip()
            if len(text) >= spec.min_chars:
                doc_id = example.get("id")
                if doc_id is None:
                    doc_id = str(len(docs))
                docs.append({"id": str(doc_id), "text": text})
                total_bytes += len(text.encode("utf-8"))

        if n_seen % _PROGRESS_EVERY == 0:
            print(
                f"        [{spec.slug}] scanned={n_seen:,} docs  kept={len(docs):,} docs  "
                f"{total_bytes / 1_000_000:.2f} MB"
            )

        if total_bytes >= spec.target_bytes:
            break

    return docs


def _fetch_spec_documents(spec: HFCorpusSpec) -> list[dict[str, str]]:
    """spec のデータセットを streaming=True で先頭から読み、文書を集める。

    ネットワークエラーなどで失敗した場合は最大 _MAX_RETRIES 回まで最初からやり直す。
    """
    last_error: Exception | None = None
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            ds = datasets.load_dataset(
                spec.hf_path, name=spec.hf_name, split=spec.split, streaming=True
            )
            return _collect_documents(spec, iter(ds))
        except Exception as exc:  # noqa: BLE001 — ネットワーク由来の様々な例外をまとめて再試行する
            last_error = exc
            print(f"[retry {attempt}/{_MAX_RETRIES}] {spec.slug} の取得中にエラー: {exc}")

    raise RuntimeError(
        f"{spec.slug}({spec.hf_path}, name={spec.hf_name}) のストリーミング取得に "
        f"{_MAX_RETRIES} 回失敗しました。ネットワーク接続を確認してください。詳細: {last_error}"
    ) from last_error


def _build_record(
    spec: HFCorpusSpec, docs: list[dict[str, str]], jsonl_bytes: bytes
) -> dict[str, Any]:
    """manifest.json 用の 1 レコードを組み立てる。"""
    n_chars = sum(len(doc["text"]) for doc in docs)
    return asdict(spec) | {
        "fetched_at": datetime.now(UTC).isoformat(),
        "n_docs": len(docs),
        "n_chars": n_chars,
        "n_bytes": len(jsonl_bytes),
        "sha256": hashlib.sha256(jsonl_bytes).hexdigest(),
    }


def download_all(dest: Path, force: bool = False) -> list[dict]:
    """全 SPECS を取得して dest/<slug>.jsonl に保存し、dest/manifest.json を書く。

    既に dest/<slug>.jsonl と manifest 内の該当レコードが両方存在し、force=False であれば
    ダウンロードをスキップしてそのレコードを再利用する。
    戻り値は manifest のレコード一覧(SPECS と同じ順序)。
    """
    dest.mkdir(parents=True, exist_ok=True)
    manifest_path = dest / "manifest.json"

    existing_by_slug: dict[str, dict] = {}
    if manifest_path.exists():
        try:
            existing_by_slug = {r["slug"]: r for r in json.loads(manifest_path.read_text("utf-8"))}
        except (json.JSONDecodeError, KeyError, TypeError):
            existing_by_slug = {}

    records: list[dict] = []
    for spec in SPECS:
        jsonl_path = dest / f"{spec.slug}.jsonl"
        if not force and jsonl_path.exists() and spec.slug in existing_by_slug:
            print(f"[skip] {spec.slug}(既存ファイルを使用)")
            records.append(existing_by_slug[spec.slug])
            continue

        print(
            f"[fetch] {spec.slug} <- {spec.hf_path}(name={spec.hf_name}, split={spec.split})  "
            f"目標 {spec.target_bytes / 1_000_000:.1f} MB"
        )
        docs = _fetch_spec_documents(spec)
        lines = [json.dumps(doc, ensure_ascii=False) for doc in docs]
        jsonl_text = "\n".join(lines) + ("\n" if lines else "")
        jsonl_bytes = jsonl_text.encode("utf-8")
        jsonl_path.write_text(jsonl_text, encoding="utf-8")

        record = _build_record(spec, docs, jsonl_bytes)
        records.append(record)
        print(
            f"        n_docs={record['n_docs']:,}  n_chars={record['n_chars']:,}  "
            f"n_bytes={record['n_bytes']:,}"
        )

    manifest_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return records


def load_texts(dest: Path, langs: tuple[str, ...] = ("en", "ja")) -> list[tuple[str, str]]:
    """manifest を読み、指定言語の文書を (lang, text) の一覧で返す。"""
    manifest_path = dest / "manifest.json"
    records = json.loads(manifest_path.read_text("utf-8"))

    texts: list[tuple[str, str]] = []
    for record in records:
        if record["lang"] not in langs:
            continue
        jsonl_path = dest / f"{record['slug']}.jsonl"
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                doc = json.loads(line)
                texts.append((record["lang"], doc["text"]))
    return texts


def load_corpus_text(
    dest: Path, langs: tuple[str, ...] = ("en", "ja"), max_bytes: int | None = None
) -> str:
    """load_texts の text を "\\n\\n" で連結して返す。

    max_bytes を指定した場合、連結後の UTF-8 バイト数がそれを超える手前(文書単位)で
    先頭から打ち切る(言語ごとの比例配分はしない)。
    """
    texts = load_texts(dest, langs)
    if max_bytes is None:
        return "\n\n".join(text for _, text in texts)

    sep_bytes = len(b"\n\n")
    parts: list[str] = []
    total_bytes = 0
    for _, text in texts:
        added = len(text.encode("utf-8")) + (sep_bytes if parts else 0)
        if total_bytes + added > max_bytes:
            break
        parts.append(text)
        total_bytes += added
    return "\n\n".join(parts)
