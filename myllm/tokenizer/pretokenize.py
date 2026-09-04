"""pre-tokenization(BPE を適用する前の粗い分割)の正規表現。

BPE をテキスト全体にそのまま掛けると、「dog.」「dog!」「dog,」のように
単語と句読点がくっついたトークンが大量にできて語彙を無駄にする。
そこで先に正規表現でチャンク(おおむね「空白 + 単語」の単位)に分け、
BPE のマージは **チャンクの内側でだけ** 起こるようにする。

GPT-2 / GPT-4(tiktoken)が使う規則をそのまま採用し、日本語での挙動を Phase 3 で観察する。
`\\p{L}`(文字)や `\\p{N}`(数字)といった Unicode カテゴリは標準の `re` にないので `regex` を使う。
"""

from __future__ import annotations

import regex

# GPT-4(cl100k_base)の分割規則。
#   (?i:'s|'t|'re|'ve|'m|'ll|'d)      英語の縮約(don't → don + 't)
#   [^\r\n\p{L}\p{N}]?\p{L}+           先頭に記号 1 個を許した文字の連続(" hello"、"こんにちは")
#   \p{N}{1,3}                         数字は最大 3 桁ずつ("2024" → "202" + "4")
#    ?[^\s\p{L}\p{N}]+[\r\n]*          記号の連続(句読点など)
#   \s*[\r\n]+ | \s+(?!\S) | \s+       改行・空白の扱い(次の単語の先頭に空白 1 個を残す)
GPT4_SPLIT_PATTERN = (
    r"'(?i:[sdmt]|ll|ve|re)"
    r"|[^\r\n\p{L}\p{N}]?+\p{L}+"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]++[\r\n]*"
    r"|\s*[\r\n]"
    r"|\s+(?!\S)"
    r"|\s+"
)

# 実験用:数字を 1 桁ずつ分ける(Llama 方式)。算術タスクへの影響を Phase 10 で見る。
DIGIT_SPLIT_PATTERN = GPT4_SPLIT_PATTERN.replace(r"\p{N}{1,3}", r"\p{N}")

# 実験用:CJK(漢字・ひらがな・カタカナ)を 1 文字ずつ分ける。
# GPT-4 規則では日本語の文は句読点まで 1 チャンクになり、BPE が長い塊を学ぶ。
# その方が良いのか、1 文字単位で始めた方が良いのかを比較する。
CJK_CLASS = r"[\p{Han}\p{Hiragana}\p{Katakana}ー]"
CJK_SPLIT_PATTERN = CJK_CLASS + "|" + GPT4_SPLIT_PATTERN

PATTERNS: dict[str, str] = {
    "gpt4": GPT4_SPLIT_PATTERN,
    "digit": DIGIT_SPLIT_PATTERN,
    "cjk": CJK_SPLIT_PATTERN,
}


def compile_pattern(pattern: str) -> regex.Pattern[str]:
    return regex.compile(pattern)


def pretokenize(text: str, pattern: str = GPT4_SPLIT_PATTERN) -> list[str]:
    """テキストをチャンクの列に分ける。連結すると元のテキストに戻る(情報を落とさない)。"""
    return compile_pattern(pattern).findall(text)
