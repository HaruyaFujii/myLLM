"""事前学習用の日英コーパスを Hugging Face から取得する(v0.1 / v1.0)。

v0.1(`V01_SPECS`)は 2 件:
  - TinyStories(en):児童向けに GPT-3.5/4 で生成された短い物語。少ない語彙で学習しやすい
  - Wikipedia 日本語版(ja):百科事典記事(`myllm.data.tokenizer_corpus` とは別の
    出力先・目標バイト数で、より大きなサンプルを取得する)

v1.0(`V10_SPECS`)は本番規模の 2 件:
  - FineWeb-Edu(en):教育的な Web ページを抽出した大規模コーパス(`sample-10BT` サブセット)
  - Wikipedia 日本語版(ja):v0.1 より大きな目標バイト数で取得する

取得・保存・読み出しの実体は `myllm.data.hf_corpus` の汎用実装を使う。

呼び出し側は **`import datasets` より前に**
`from myllm.utils.paths import configure_caches; configure_caches()` を呼ぶこと。
"""

from __future__ import annotations

from pathlib import Path

from myllm.data.hf_corpus import HFCorpusSpec, download_specs, load_corpus_text, load_texts

V01_SPECS: list[HFCorpusSpec] = [
    HFCorpusSpec(
        slug="en_tinystories",
        lang="en",
        hf_path="roneneldan/TinyStories",
        hf_name=None,
        split="train",
        target_bytes=400_000_000,
        min_chars=100,
        license="CDLA-Sharing-1.0 (TinyStories)",
        url="https://huggingface.co/datasets/roneneldan/TinyStories",
    ),
    HFCorpusSpec(
        slug="ja_wikipedia",
        lang="ja",
        hf_path="wikimedia/wikipedia",
        hf_name="20231101.ja",
        split="train",
        target_bytes=25_000_000,
        min_chars=300,
        license="CC BY-SA 4.0 / GFDL (Wikipedia)",
        url="https://huggingface.co/datasets/wikimedia/wikipedia",
    ),
]


def download_all(dest: Path, force: bool = False) -> list[dict]:
    """V01_SPECS を取得して dest に保存する(詳細は hf_corpus.download_specs を参照)。"""
    return download_specs(V01_SPECS, dest, force)


V10_SPECS: list[HFCorpusSpec] = [
    HFCorpusSpec(
        slug="en_fineweb_edu",
        lang="en",
        hf_path="HuggingFaceFW/fineweb-edu",
        hf_name="sample-10BT",
        split="train",
        target_bytes=5_000_000_000,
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
        target_bytes=1_400_000_000,
        min_chars=300,
        license="CC BY-SA 4.0 / GFDL (Wikipedia)",
        url="https://huggingface.co/datasets/wikimedia/wikipedia",
    ),
]


def download_v10(dest: Path, force: bool = False) -> list[dict]:
    """V10_SPECS を取得して dest に保存する(詳細は hf_corpus.download_specs を参照)。"""
    return download_specs(V10_SPECS, dest, force)


__all__ = [
    "V01_SPECS",
    "V10_SPECS",
    "HFCorpusSpec",
    "download_all",
    "download_v10",
    "load_corpus_text",
    "load_texts",
]
