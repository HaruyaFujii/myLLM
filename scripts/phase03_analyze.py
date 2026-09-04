"""Phase 3:学習した Tokenizer を分析する。

  1. held-out(Phase 2 の TinyShakespeare / 青空文庫。学習データとは別ドメイン)での圧縮率
     語彙サイズ 8K / 16K / 32K … は、学習済みマージの **先頭を切り詰める** だけで得られる
     (BPE のマージは順序付きなので、32K の先頭 8K−256 個 = 8K 語彙の学習結果と同一)
  2. 語彙の構成(日本語トークンの割合、ASCII のみ、マルチバイト文字の途中で切れたもの)
  3. held-out で頻出するトークン上位
  4. Embedding パラメータ数(語彙 × d_model)
  5. HF tokenizers(Rust)を同じコーパス・同じ規則で学習し、学習時間・符号化速度・圧縮率を比較
  6. 自作 → HF 変換(hf_bridge)の符号化一致を held-out 全文で確認

使い方:
    uv run python scripts/phase03_analyze.py --tokenizer data/tokenizer/myllm-32k.json
"""

from __future__ import annotations

import argparse
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.paths import DATA_DIR, configure_caches  # noqa: E402

configure_caches()

from tokenizers import Regex, Tokenizer, models, pre_tokenizers, trainers  # noqa: E402

from myllm.data.char_corpus import load_documents  # noqa: E402
from myllm.data.tokenizer_corpus import load_texts  # noqa: E402
from myllm.tokenizer.bpe import N_BYTES, BPETokenizer  # noqa: E402
from myllm.tokenizer.hf_bridge import to_hf_tokenizer  # noqa: E402
from myllm.utils.experiment import ExperimentDir  # noqa: E402

CHAR_DIR = DATA_DIR / "raw" / "char"
TOKENIZER_RAW = DATA_DIR / "raw" / "tokenizer"


def truncate(tok: BPETokenizer, vocab_size: int) -> BPETokenizer:
    """先頭 vocab_size − 256 個のマージだけを使う小さい Tokenizer を作る。"""
    if vocab_size > tok.base_vocab_size:
        raise ValueError(f"{vocab_size} > 学習済み語彙 {tok.base_vocab_size}")
    merges = dict(list(tok.merges.items())[: vocab_size - N_BYTES])
    specials = {
        t: vocab_size + i
        for i, (t, _) in enumerate(sorted(tok.special_tokens.items(), key=lambda kv: kv[1]))
    }
    return BPETokenizer(merges, tok.pattern, specials)


def is_cjk(ch: str) -> bool:
    name = unicodedata.name(ch, "")
    return name.startswith(("CJK", "HIRAGANA", "KATAKANA")) or ch == "ー"


def classify_token(b: bytes) -> str:
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        return "partial_utf8"  # マルチバイト文字の途中で切れている
    if any(is_cjk(c) for c in s):
        return "cjk"
    if s.isascii():
        return "ascii"
    return "other_unicode"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tokenizer", type=Path, default=DATA_DIR / "tokenizer" / "myllm-32k.json")
    parser.add_argument("--vocab-sizes", default="4096,8192,16384,32768")
    parser.add_argument(
        "--skip-hf-train", action="store_true", help="HF tokenizers の学習比較を省く"
    )
    parser.add_argument("--name", default="phase03_analyze")
    args = parser.parse_args()

    tok = BPETokenizer.load(args.tokenizer)
    exp = ExperimentDir.create(args.name)
    metrics: dict[str, float] = {}
    print(f"tokenizer: {args.tokenizer}  vocab={tok.vocab_size} (base {tok.base_vocab_size})")

    # held-out:Phase 2 の文字コーパス(学習に使っていない、別ドメイン)
    held = {"en": "", "ja": ""}
    for _slug, lang, text in load_documents(CHAR_DIR):
        held[lang] += text + "\n\n"
    held_bytes = {k: len(v.encode("utf-8")) for k, v in held.items()}
    print(f"held-out: en {held_bytes['en'] / 1e6:.2f} MB, ja {held_bytes['ja'] / 1e6:.2f} MB")

    # ---- 1. 語彙サイズ vs 圧縮率 ----
    sizes = [int(s) for s in args.vocab_sizes.split(",") if int(s) <= tok.base_vocab_size]
    print("\n[1] 語彙サイズと圧縮率(held-out)  ※ Embedding params は tie 前提で vocab × d_model")
    print(
        f"{'vocab':>7} {'en B/tok':>9} {'ja B/tok':>9} {'ja chars/tok':>13} {'emb@256':>9} {'emb@512':>9} {'emb@768':>9}"
    )
    for v in sizes:
        t = truncate(tok, v)
        row = {}
        for lang in ("en", "ja"):
            n = len(t.encode(held[lang]))
            row[lang] = held_bytes[lang] / n
            metrics[f"v{v}_{lang}_bytes_per_token"] = row[lang]
            if lang == "ja":
                row["ja_chars"] = len(held["ja"]) / n
        print(
            f"{v:>7} {row['en']:>9.2f} {row['ja']:>9.2f} {row['ja_chars']:>13.2f} {v * 256 / 1e6:>8.1f}M {v * 512 / 1e6:>8.1f}M {v * 768 / 1e6:>8.1f}M"
        )

    # ---- 2. 語彙の構成 ----
    kinds = Counter(classify_token(b) for b in tok.vocab.values())
    print(f"\n[2] 語彙の構成(base {tok.base_vocab_size})")
    for k, c in kinds.most_common():
        print(f"  {k:<14} {c:>6}  {c / tok.base_vocab_size:6.1%}")
        metrics[f"vocab_{k}"] = c
    lengths = Counter(len(b) for b in tok.vocab.values())
    print(
        "  トークン長(バイト)の分布: "
        + ", ".join(f"{n}B:{c}" for n, c in sorted(lengths.items())[:12])
        + " ..."
    )
    print(f"  最長トークン: {max(tok.vocab.values(), key=len)!r}")

    # ---- 3. 頻出トークン ----
    print("\n[3] held-out での頻出トークン上位 25")
    for lang in ("en", "ja"):
        cnt = Counter(tok.encode(held[lang]))
        top = ", ".join(repr(tok.decode([i])) for i, _ in cnt.most_common(25))
        print(f"  {lang}: {top}")

    # ---- 6. HF 変換の一致確認と符号化速度 ----
    # 速度は公平に測る:自作は新しいインスタンス(チャンクのキャッシュが空)、HF は文書のバッチ処理
    # (Rust 実装はマルチスレッドのバッチ処理で速さが出る)。一致確認は ID 列の完全一致。
    hf_ours = to_hf_tokenizer(tok)
    for lang in ("en", "ja"):
        docs_lang = [t for _s, lg, t in load_documents(CHAR_DIR, (lang,))]
        cold = BPETokenizer.load(args.tokenizer)
        t0 = time.perf_counter()
        ours = [cold.encode(d) for d in docs_lang]
        t_ours = time.perf_counter() - t0
        t0 = time.perf_counter()
        theirs = [e.ids for e in hf_ours.encode_batch(docs_lang)]
        t_hf = time.perf_counter() - t0
        same = ours == theirs
        nbytes = sum(len(d.encode("utf-8")) for d in docs_lang)
        print(
            f"\n[6] hf_bridge 一致({lang}): {'OK' if same else 'MISMATCH'}  "
            f"自作(cold) {nbytes / t_ours / 1e6:.2f} MB/s, HF(batch) {nbytes / t_hf / 1e6:.1f} MB/s  → HF は {t_ours / t_hf:.0f} 倍速"
        )
        metrics[f"bridge_match_{lang}"] = float(same)
        metrics[f"encode_mbps_ours_{lang}"] = nbytes / t_ours / 1e6
        metrics[f"encode_mbps_hf_{lang}"] = nbytes / t_hf / 1e6

    # ---- 5. HF tokenizers を同条件で学習(対照実験) ----
    if not args.skip_hf_train:
        docs = load_texts(TOKENIZER_RAW)
        texts = [t for _, t in docs]
        hf = Tokenizer(models.BPE())
        hf.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(tok.pattern), behavior="isolated"),
                pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
            ]
        )
        trainer = trainers.BpeTrainer(
            vocab_size=tok.base_vocab_size,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        t0 = time.perf_counter()
        hf.train_from_iterator(texts, trainer=trainer)
        t_hf_train = time.perf_counter() - t0
        print(
            f"\n[5] HF tokenizers を同じコーパス・同じ規則で学習: {t_hf_train:.1f}s (vocab {hf.get_vocab_size()})"
        )
        for lang in ("en", "ja"):
            n_hf = len(hf.encode(held[lang]).ids)
            n_ours = len(tok.encode(held[lang]))
            print(
                f"  {lang}: HF {held_bytes[lang] / n_hf:.2f} B/tok vs 自作 {held_bytes[lang] / n_ours:.2f} B/tok"
            )
            metrics[f"hf_trained_{lang}_bytes_per_token"] = held_bytes[lang] / n_hf
        metrics["hf_train_sec"] = t_hf_train

    exp.save_config(vars(args) | {"tokenizer": str(args.tokenizer)})
    exp.log_metrics(0, **metrics)
    print(f"\nSaved: {exp.path}")


if __name__ == "__main__":
    main()
