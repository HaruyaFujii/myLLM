"""Tokenizer 学習用の日英コーパスを Hugging Face から取得する。

対象は 2 件:
  - FineWeb-Edu(en):教育的な品質でフィルタされた英語 Web テキスト
  - Wikipedia 日本語版(ja):百科事典記事

取得・保存・読み出しの実体は `myllm.data.hf_corpus` の汎用実装(`download_specs` /
`load_texts` / `load_corpus_text`)を使う。このモジュールは SPECS を固定した薄いラッパ。

呼び出し側は **`import datasets` より前に**
`from myllm.utils.paths import configure_caches; configure_caches()` を呼ぶこと。
"""

from __future__ import annotations

from pathlib import Path

from myllm.data.hf_corpus import HFCorpusSpec, download_specs, load_corpus_text, load_texts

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


def download_all(dest: Path, force: bool = False) -> list[dict]:
    """SPECS を取得して dest に保存する(詳細は hf_corpus.download_specs を参照)。"""
    return download_specs(SPECS, dest, force)


__all__ = [
    "SPECS",
    "HFCorpusSpec",
    "download_all",
    "load_corpus_text",
    "load_texts",
]
