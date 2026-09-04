"""Web コーパスの品質フィルタ(Phase 6、学習用実装)。

「ダウンロードして終わり」にせず、ゴミ文書を落とす。判定はすべて単純なヒューリスティック
(FineWeb / Gopher / C4 で使われている規則の簡略版)。各規則は「なぜ落とすか」を docstring に書く。
除外理由ごとの件数を集計して返すので、閾値の調整根拠になる。

日英で文字の性質が違う(日本語は空白で区切らない、1 文字の情報量が多い)ため、閾値を言語ごとに持つ。
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class CleanConfig:
    lang: str = "en"
    min_chars: int = 200  # 短すぎる文書(ナビゲーションの断片など)
    max_chars: int = 200_000  # 長すぎる文書(ログ・データダンプ)
    max_symbol_ratio: float = 0.1  # 記号(# や | や {})の比率。表・コード・マークアップの残骸
    max_digit_ratio: float = 0.3  # 数字の比率。表・座標・ID の列挙
    min_alpha_ratio: float = 0.6  # 文字(言語の文字)の比率
    max_dup_line_ratio: float = 0.3  # 同じ行の繰り返し(テンプレート・ボイラープレート)
    max_line_length: int = 5_000  # 1 行が異常に長い(改行のないダンプ)
    min_mean_word_length: float = 2.0  # 英語のみ。極端に短い語ばかり
    max_mean_word_length: float = 12.0  # 英語のみ。URL・ハッシュの列挙
    max_bullet_ratio: float = 0.9  # 箇条書き記号で始まる行の比率
    boilerplate_patterns: tuple[str, ...] = (
        r"cookie",
        r"javascript",
        r"terms of (use|service)",
        r"privacy policy",
        r"all rights reserved",
        r"クッキー",
        r"利用規約",
        r"プライバシーポリシー",
        r"javascript を有効",
        r"著作権.*無断",
    )
    max_boilerplate_hits: int = 2  # 上のパターンが何行に出たら落とすか


EN_CONFIG = CleanConfig(lang="en")
JA_CONFIG = CleanConfig(
    lang="ja",
    min_chars=100,
    min_alpha_ratio=0.5,  # 日本語は句読点・括弧が多い
    max_symbol_ratio=0.15,
)

_BULLET_RE = re.compile(r"^\s*([-*•・●○■□◆◇▶►]|\d+[.)]|[（(]\d+[)）])\s*")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")


def _char_classes(text: str) -> Counter:
    """文字を alpha / digit / space / symbol / other に分類して数える。"""
    counts: Counter = Counter()
    for ch in text:
        if ch.isspace():
            counts["space"] += 1
        elif ch.isdigit():
            counts["digit"] += 1
        elif ch.isalpha():
            counts["alpha"] += 1
        elif unicodedata.category(ch).startswith("P"):
            counts["punct"] += 1
        else:
            counts["symbol"] += 1
    return counts


def reject_reason(text: str, cfg: CleanConfig) -> str | None:
    """文書を残すなら None、落とすなら理由(規則名)を返す。最初に当たった規則で止める。"""
    n = len(text)
    if n < cfg.min_chars:
        return "too_short"
    if n > cfg.max_chars:
        return "too_long"

    lines = [ln for ln in text.split("\n") if ln.strip()]
    if not lines:
        return "empty"
    if max(len(ln) for ln in lines) > cfg.max_line_length:
        return "long_line"
    # 同じ行の繰り返し(行の集合の大きさが小さい)
    dup_ratio = 1.0 - len(set(lines)) / len(lines)
    if len(lines) >= 5 and dup_ratio > cfg.max_dup_line_ratio:
        return "duplicate_lines"
    bullet_ratio = sum(1 for ln in lines if _BULLET_RE.match(ln)) / len(lines)
    if len(lines) >= 5 and bullet_ratio > cfg.max_bullet_ratio:
        return "bullets"

    counts = _char_classes(text)
    non_space = max(n - counts["space"], 1)
    if counts["symbol"] / non_space > cfg.max_symbol_ratio:
        return "symbols"
    if counts["digit"] / non_space > cfg.max_digit_ratio:
        return "digits"
    if counts["alpha"] / non_space < cfg.min_alpha_ratio:
        return "low_alpha"

    if cfg.lang == "en":
        words = _URL_RE.sub("", text).split()
        if words:
            mean_len = sum(len(w) for w in words) / len(words)
            if mean_len < cfg.min_mean_word_length:
                return "short_words"
            if mean_len > cfg.max_mean_word_length:
                return "long_words"

    lowered = text.lower()
    hits = sum(1 for pat in cfg.boilerplate_patterns if re.search(pat, lowered))
    if hits > cfg.max_boilerplate_hits:
        return "boilerplate"
    return None


def normalize(text: str) -> str:
    """改行を LF に、Unicode を NFKC に正規化し、3 連続以上の空行を詰める。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_documents(texts: Iterable[str], cfg: CleanConfig) -> Iterator[tuple[str | None, str]]:
    """(採用したテキスト or None, 理由) を順に返す。理由は採用なら "kept"。"""
    for text in texts:
        text = normalize(text)
        reason = reject_reason(text, cfg)
        yield (text, "kept") if reason is None else (None, reason)


def summarize(reasons: Iterable[str]) -> str:
    counts = Counter(reasons)
    total = sum(counts.values())
    lines = [f"{r:<16} {c:>9,}  {c / total:6.1%}" for r, c in counts.most_common()]
    return "\n".join(lines)
