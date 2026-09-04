"""Phase 3:byte-level BPE の正しさ。

- 任意の UTF-8 文字列で decode(encode(x)) == x(絵文字、結合文字、日本語、改行、空文字列)
- 学習したマージが期待どおり(最頻ペアが最初に結合される)
- 特殊トークンの roundtrip と、無効化(allowed_special="none")
- save / load で同じ符号化になる
- pre-tokenize はテキストを落とさない(連結すると元に戻る)
- 学習時の符号化と encode() の符号化が一致する(rank 順の適用が正しい)
"""

from __future__ import annotations

import pytest

from myllm.tokenizer.bpe import BPETokenizer, merge_pair
from myllm.tokenizer.pretokenize import (
    CJK_SPLIT_PATTERN,
    DIGIT_SPLIT_PATTERN,
    GPT4_SPLIT_PATTERN,
    pretokenize,
)
from myllm.tokenizer.special import ENDOFTEXT, IM_END, IM_START, SPECIAL_TOKENS

SAMPLE_TEXT = (
    "Hello, world! hello hello world.\n"
    "吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。\n"
    "Numbers: 2024, 3.14159, 1,000,000.\n"
    "Emoji 🐱‍👤 and combining é and tabs\t\tand   spaces.\n"
    "don't you're I'll we've it's\n"
) * 3


@pytest.fixture(scope="module")
def tok() -> BPETokenizer:
    return BPETokenizer.train(SAMPLE_TEXT, vocab_size=400)


def test_merge_pair() -> None:
    assert merge_pair([1, 2, 3, 1, 2, 1], (1, 2), 9) == [9, 3, 9, 1]
    assert merge_pair([1, 1, 1], (1, 1), 9) == [9, 1]  # 左から貪欲に
    assert merge_pair([], (1, 2), 9) == []


@pytest.mark.parametrize(
    "text",
    [
        "",
        "a",
        " ",
        "Hello, world!",
        "吾輩は猫である。",
        "改行\nと\r\nタブ\tと　全角スペース",
        "🐱‍👤👨‍👩‍👧‍👦",
        "é (結合文字) と ﬁ (合字)",
        "混在 mixed 텍스트 текст نص",
        "学習データに無い文字 𠮷野家",  # サロゲートペア相当の 4 バイト文字
    ],
)
def test_roundtrip(tok: BPETokenizer, text: str) -> None:
    assert tok.decode(tok.encode(text)) == text


def test_first_merge_is_most_frequent_pair() -> None:
    text = "aaaa bbbb aaaa"  # "aa" が最頻
    t = BPETokenizer.train(text, vocab_size=257, special_tokens=None)
    (pair, idx), *_ = t.merges.items()
    assert pair == (ord("a"), ord("a"))
    assert idx == 256
    assert t.vocab[256] == b"aa"


def test_vocab_sizes(tok: BPETokenizer) -> None:
    assert tok.base_vocab_size == 400
    assert tok.vocab_size == 400 + len(SPECIAL_TOKENS)
    assert tok.special_tokens[ENDOFTEXT] == 400
    assert len(set(tok.vocab.values())) == 400  # 重複するトークンがない


def test_encoding_matches_training_segmentation() -> None:
    """学習時に単語がどう分かれたかと、encode() の結果が一致すること。

    学習では「最頻ペアを順に結合」し、encode では「rank 最小のペアを順に結合」する。
    両者が同じ結果になることが、マージを rank 順に適用する設計の正しさの根拠。
    """
    text = "low lower lowest newer wider " * 20
    t = BPETokenizer.train(text, vocab_size=280, special_tokens=None)
    for word in ["low", " lower", " lowest", " newer", " wider"]:
        ids = t.encode(word)
        assert t.decode(ids) == word
        # 学習に十分出た単語は数トークン以下にまとまる
        assert len(ids) <= 3


def test_special_tokens_roundtrip(tok: BPETokenizer) -> None:
    text = f"{IM_START}user\nこんにちは{IM_END}{ENDOFTEXT}"
    ids = tok.encode(text)
    assert ids[0] == tok.special_tokens[IM_START]
    assert ids[-1] == tok.special_tokens[ENDOFTEXT]
    assert tok.special_tokens[IM_END] in ids
    assert tok.decode(ids) == text


def test_special_tokens_can_be_disabled(tok: BPETokenizer) -> None:
    ids = tok.encode(ENDOFTEXT, allowed_special="none")
    assert tok.special_tokens[ENDOFTEXT] not in ids
    assert tok.decode(ids) == ENDOFTEXT  # 文字列としては保たれる


def test_save_load_roundtrip(tok: BPETokenizer, tmp_path) -> None:
    path = tmp_path / "tok.json"
    tok.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.merges == tok.merges
    assert loaded.special_tokens == tok.special_tokens
    assert loaded.encode(SAMPLE_TEXT) == tok.encode(SAMPLE_TEXT)


def test_decode_unknown_id_raises(tok: BPETokenizer) -> None:
    with pytest.raises(KeyError):
        tok.decode([tok.vocab_size + 100])


@pytest.mark.parametrize("pattern", [GPT4_SPLIT_PATTERN, DIGIT_SPLIT_PATTERN, CJK_SPLIT_PATTERN])
def test_pretokenize_is_lossless(pattern: str) -> None:
    assert "".join(pretokenize(SAMPLE_TEXT, pattern)) == SAMPLE_TEXT


def test_pretokenize_behaviour() -> None:
    chunks = pretokenize("Hello world, it's 2024!")
    assert chunks == ["Hello", " world", ",", " it", "'s", " ", "202", "4", "!"]
    # 数字 1 桁分割
    assert pretokenize("2024", DIGIT_SPLIT_PATTERN) == ["2", "0", "2", "4"]
    # GPT-4 規則では日本語の文は句読点まで 1 チャンク、CJK 規則では 1 文字ずつ
    assert pretokenize("吾輩は猫である。") == ["吾輩は猫である", "。"]
    assert pretokenize("吾輩は猫", CJK_SPLIT_PATTERN) == ["吾", "輩", "は", "猫"]


def test_hf_bridge_matches_ours(tok: BPETokenizer) -> None:
    """HF tokenizers に変換したものが、自作版と同じ ID 列を出す(実用実装への切替の前提)。"""
    from myllm.tokenizer.hf_bridge import to_hf_tokenizer

    hf = to_hf_tokenizer(tok)
    assert hf.get_vocab_size() == tok.vocab_size
    texts = [
        SAMPLE_TEXT,
        "吾輩は猫である。名前はまだ無い。  Hello,   world!!\n\n2024年12月31日",
        f"{IM_START}system\nYou are MyLLM.{IM_END}\n{IM_START}user\n1+1は?{IM_END}{ENDOFTEXT}",
        "🐱‍👤 émoji ﬁ 𠮷",
    ]
    for text in texts:
        assert hf.encode(text).ids == tok.encode(text), text[:40]
        assert hf.decode(tok.encode(text), skip_special_tokens=False) == text
