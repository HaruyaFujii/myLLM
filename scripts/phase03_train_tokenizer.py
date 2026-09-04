"""Phase 3:自作 byte-level BPE を日英コーパスで学習して保存する。

使い方:
    uv run python scripts/phase03_train_tokenizer.py                                   # 32K、en+ja、GPT-4 規則
    uv run python scripts/phase03_train_tokenizer.py --langs ja --pattern cjk --vocab-size 8192 --out data/tokenizer/exp_ja_cjk_8k.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.paths import DATA_DIR, configure_caches  # noqa: E402

configure_caches()

from myllm.data.tokenizer_corpus import load_texts  # noqa: E402
from myllm.tokenizer.bpe import BPETokenizer  # noqa: E402
from myllm.tokenizer.pretokenize import PATTERNS  # noqa: E402
from myllm.utils.experiment import ExperimentDir  # noqa: E402

TOKENIZER_RAW = DATA_DIR / "raw" / "tokenizer"
TOKENIZER_OUT = DATA_DIR / "tokenizer"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=32768,
        help="BPE 語彙(バイト + マージ)。特殊トークンは別枠",
    )
    parser.add_argument("--langs", default="en,ja")
    parser.add_argument("--pattern", choices=sorted(PATTERNS), default="gpt4")
    parser.add_argument(
        "--max-bytes", type=int, default=None, help="学習に使う最大バイト数(デバッグ用)"
    )
    parser.add_argument("--out", type=Path, default=TOKENIZER_OUT / "myllm-32k.json")
    parser.add_argument("--name", default="phase03_train_tokenizer")
    args = parser.parse_args()

    langs = tuple(args.langs.split(","))
    docs = load_texts(TOKENIZER_RAW, langs)
    per_lang = {lang: sum(len(t.encode("utf-8")) for lg, t in docs if lg == lang) for lang in langs}
    text = "\n\n".join(t for _, t in docs)
    if args.max_bytes is not None:
        text = text.encode("utf-8")[: args.max_bytes].decode("utf-8", errors="ignore")
    n_bytes = len(text.encode("utf-8"))
    print(
        f"corpus: {len(docs):,} docs, {n_bytes / 1e6:.1f} MB  "
        + "  ".join(f"{k}={v / 1e6:.1f}MB" for k, v in per_lang.items())
    )
    print(f"vocab_size={args.vocab_size}  pattern={args.pattern}  out={args.out}")

    t0 = time.perf_counter()
    tok = BPETokenizer.train(
        text, vocab_size=args.vocab_size, pattern=PATTERNS[args.pattern], verbose=True
    )
    train_sec = time.perf_counter() - t0
    tok.save(args.out)

    # 学習データ自身に対する圧縮率(held-out の評価は phase03_analyze.py で行う)
    t0 = time.perf_counter()
    n_tokens = len(tok.encode(text))
    enc_sec = time.perf_counter() - t0
    print(f"\ntrain {train_sec:.0f}s, encode {enc_sec:.0f}s ({n_bytes / enc_sec / 1e6:.2f} MB/s)")
    print(
        f"tokens={n_tokens:,}  bytes/token={n_bytes / n_tokens:.2f}  vocab={tok.vocab_size} (base {tok.base_vocab_size} + special {len(tok.special_tokens)})"
    )

    exp = ExperimentDir.create(args.name)
    exp.save_config(
        vars(args) | {"langs": langs, "corpus_bytes": n_bytes, "per_lang_bytes": per_lang}
    )
    exp.log_metrics(
        0,
        train_sec=train_sec,
        encode_sec=enc_sec,
        encode_mb_per_s=n_bytes / enc_sec / 1e6,
        n_tokens=n_tokens,
        bytes_per_token=n_bytes / n_tokens,
        vocab_size=tok.vocab_size,
    )
    exp.append_notes(
        f"# Tokenizer 学習\n\n- out: {args.out}\n- {n_bytes / 1e6:.1f} MB, vocab {args.vocab_size}, pattern {args.pattern}\n- train {train_sec:.0f}s, bytes/token {n_bytes / n_tokens:.2f}"
    )
    print(f"Saved: {args.out}  /  {exp.path}")


if __name__ == "__main__":
    main()
