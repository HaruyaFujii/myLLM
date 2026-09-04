"""自作 BPE を Hugging Face `tokenizers`(Rust 実装)に変換する橋渡し(実用実装への切替口)。

CLAUDE.md §4 の方針:学習用実装(`bpe.py`)で仕組みを理解し、一致確認を済ませた上で
高速なライブラリ実装に切り替える。マージ規則・pre-tokenize 規則・特殊トークンをそのまま移すので、
符号化結果は自作版と **完全に一致** する(テストで保証)。Phase 5〜6 で数十億トークンを
符号化するときはこちらを使う(自作版の約 100 倍速)。

仕組み:HF の byte-level BPE は、バイト値を「表示可能な Unicode 文字」に 1 対 1 で写像した
文字列の上で BPE を動かす(GPT-2 由来の作法)。そこで自作語彙の各バイト列を同じ写像で
文字列に変え、HF の `models.BPE` にそのまま渡す。
"""

from __future__ import annotations

from functools import lru_cache

from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers

from myllm.tokenizer.bpe import BPETokenizer


@lru_cache(maxsize=1)
def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 の byte → 表示可能文字 の写像。

    表示可能な ASCII / Latin-1 の 188 文字はそのまま使い、制御文字・空白などの残り 68 バイトを
    U+0100 以降の文字に割り当てる。空白を含むトークンをテキストとして安全に扱うための工夫。
    """
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    mapping = {b: chr(b) for b in printable}
    n = 0
    for b in range(256):
        if b not in mapping:
            mapping[b] = chr(256 + n)
            n += 1
    return mapping


def token_to_str(token: bytes) -> str:
    table = bytes_to_unicode()
    return "".join(table[b] for b in token)


def to_hf_tokenizer(tok: BPETokenizer) -> Tokenizer:
    """自作 BPETokenizer と同じ符号化をする HF Tokenizer を作る。"""
    vocab = {token_to_str(b): idx for idx, b in tok.vocab.items()}
    merges = [(token_to_str(tok.vocab[a]), token_to_str(tok.vocab[b])) for (a, b) in tok.merges]
    hf = Tokenizer(models.BPE(vocab=vocab, merges=merges, byte_fallback=False))
    # 1) 自作と同じ正規表現でチャンクに分け、2) 各チャンクのバイトを上の写像で文字に変える
    hf.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(tok.pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    hf.decoder = decoders.ByteLevel()
    # 特殊トークンは語彙の直後から順に ID が振られる。自作側と同じ順序で追加すれば ID も一致する
    specials = sorted(tok.special_tokens.items(), key=lambda kv: kv[1])
    for i, (_text, idx) in enumerate(specials):
        assert idx == tok.base_vocab_size + i, "特殊トークン ID が連番でない"
    hf.add_special_tokens(
        [AddedToken(text, special=True, normalized=False) for text, _ in specials]
    )
    return hf
