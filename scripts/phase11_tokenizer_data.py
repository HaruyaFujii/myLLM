"""Phase 11:Tokenizer アブレーション用の Tokenizer と学習データを作る。

uv run python scripts/phase11_tokenizer_data.py                 # 全部(Tokenizer 5 種の学習 + トークン化)
uv run python scripts/phase11_tokenizer_data.py --only v16k     # 1 種だけ

手順:
  1. Phase 3 と同じコーパス(data/raw/tokenizer、日英 15MB)で Tokenizer を学習し data/tokenizer/abl_<name>.json に保存。
     v32k は本線の myllm-32k.json をそのまま使う(**同じ文書サブセットで比較するための基準**)。
  2. v1.0 の dedup 済み JSONL の先頭から英 125K 文書・日 12K 文書を抜く(約 130M / 32M トークン相当。
     100M トークンの学習に 0.8 : 0.2 で足りる)。
  3. 各 Tokenizer でサブセットを .bin にする(data/processed/ablation_tok/<name>/)。val は文書単位 1%。

比較の指標は **bits/byte**(語彙が違うと loss/token は比べられない)。`scripts/eval.py` の perplexity が出す。
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.paths import DATA_DIR, configure_caches  # noqa: E402

configure_caches()

from myllm.data.tokenize import tokenize_jsonl_to_bin  # noqa: E402
from myllm.data.tokenizer_corpus import load_texts  # noqa: E402
from myllm.tokenizer.bpe import BPETokenizer  # noqa: E402
from myllm.tokenizer.pretokenize import PATTERNS  # noqa: E402

TOKENIZER_RAW = DATA_DIR / "raw" / "tokenizer"
DEDUP_DIR = DATA_DIR / "processed" / "v1_0" / "dedup"
OUT_DIR = DATA_DIR / "processed" / "ablation_tok"
SUBSET_DOCS = {"en_fineweb_edu": 125_000, "ja_wikipedia": 12_000}

# name → (BPE 語彙サイズ, 前分割パターン)。None は本線の Tokenizer を流用
TOKENIZERS: dict[str, tuple[int, str] | None] = {
    "v32k": None,
    "v16k": (16384, "gpt4"),
    "v64k": (65536 - 40, "gpt4"),  # 特殊トークン 40 を足して uint16 に収める
    "digit": (32768, "digit"),
    "cjk": (32768, "cjk"),
}


def tokenizer_path(name: str) -> Path:
    return DATA_DIR / "tokenizer" / ("myllm-32k.json" if name == "v32k" else f"abl_{name}.json")


def train_tokenizer(name: str) -> None:
    spec = TOKENIZERS[name]
    path = tokenizer_path(name)
    if spec is None or path.exists():
        print(f"[tokenizer] {name}: 既存 {path}")
        return
    vocab, pattern = spec
    docs = load_texts(TOKENIZER_RAW, ("en", "ja"))
    text = "\n\n".join(t for _, t in docs)
    t0 = time.perf_counter()
    tok = BPETokenizer.train(text, vocab_size=vocab, pattern=PATTERNS[pattern])
    tok.save(path)
    print(
        f"[tokenizer] {name}: vocab {tok.vocab_size} pattern {pattern} {time.perf_counter() - t0:.0f}s → {path}"
    )


def make_subset() -> dict[str, Path]:
    out = {}
    sub_dir = OUT_DIR / "subset"
    sub_dir.mkdir(parents=True, exist_ok=True)
    for slug, n in SUBSET_DOCS.items():
        dst = sub_dir / f"{slug}.jsonl"
        if not dst.exists():
            with (
                (DEDUP_DIR / f"{slug}.jsonl").open(encoding="utf-8") as f,
                dst.open("w", encoding="utf-8") as g,
            ):
                for line in itertools.islice(f, n):
                    g.write(line)
            print(f"[subset] {slug}: {n:,} docs → {dst}")
        out[slug] = dst
    return out


def tokenize(name: str, subset: dict[str, Path]) -> None:
    out_dir = OUT_DIR / name
    for slug, src in subset.items():
        if (out_dir / f"{slug}_train.bin").exists():
            print(f"[tokenize] {name}/{slug}: 既存")
            continue
        stats = tokenize_jsonl_to_bin(src, out_dir, tokenizer_path(name), val_fraction=0.01)
        print(
            f"[tokenize] {name}/{slug}: {stats['n_docs']:,} docs, train {stats['n_tokens_train']:,} tok, "
            f"val {stats['n_tokens_val']:,} tok, {stats['seconds']:.0f}s"
        )
        (out_dir / "stats.jsonl").open("a", encoding="utf-8").write(
            json.dumps(stats, ensure_ascii=False) + "\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--only", default=None, choices=sorted(TOKENIZERS))
    args = parser.parse_args()
    subset = make_subset()
    for name in TOKENIZERS:
        if args.only and name != args.only:
            continue
        train_tokenizer(name)
        tokenize(name, subset)


if __name__ == "__main__":
    main()
