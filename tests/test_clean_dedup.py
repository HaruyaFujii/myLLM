"""Phase 6:クリーニング規則と重複除去の正しさ。"""

from __future__ import annotations

import numpy as np

from myllm.data.clean import EN_CONFIG, JA_CONFIG, clean_documents, normalize, reject_reason
from myllm.data.dedup import (
    LSHIndex,
    MinHasher,
    deduplicate,
    estimate_jaccard,
    exact_hash,
    shingles,
)

GOOD_EN = (
    "The quick brown fox jumps over the lazy dog. This sentence is repeated to make a paragraph "
    "that is long enough to pass the minimum length filter used by the cleaning step. "
) * 3
GOOD_JA = (
    "吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。何でも薄暗いじめじめした所でニャーニャー泣いていた事だけは記憶している。"
    * 3
)


def test_good_documents_are_kept() -> None:
    assert reject_reason(GOOD_EN, EN_CONFIG) is None
    assert reject_reason(GOOD_JA, JA_CONFIG) is None


def test_typical_garbage_is_rejected() -> None:
    assert reject_reason("short", EN_CONFIG) == "too_short"
    assert reject_reason("| a | b | c |\n" * 40, EN_CONFIG) in {
        "symbols",
        "duplicate_lines",
        "low_alpha",
    }
    assert reject_reason("12345 67890 " * 40, EN_CONFIG) in {"digits", "low_alpha"}
    assert reject_reason("- item\n" * 30, EN_CONFIG) in {"duplicate_lines", "bullets"}
    assert reject_reason("Home\nAbout\n" * 30, EN_CONFIG) == "duplicate_lines"
    assert reject_reason("x" * 6000 + "\n" + GOOD_EN, EN_CONFIG) == "long_line"
    hashes = " ".join("a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6" for _ in range(30))
    assert reject_reason(hashes, EN_CONFIG) in {"long_words", "digits", "low_alpha"}
    boiler = (
        GOOD_EN
        + "\nWe use cookies. Please enable JavaScript. See our privacy policy and terms of use."
    )
    assert reject_reason(boiler, EN_CONFIG) == "boilerplate"


def test_normalize() -> None:
    assert normalize("a\r\nb\r\n\r\n\r\n\r\nc　ＡＢＣ") == "a\nb\n\nc ABC"


def test_clean_documents_reports_reasons() -> None:
    out = list(clean_documents([GOOD_EN, "tiny", GOOD_JA], EN_CONFIG))
    assert out[0][1] == "kept" and out[0][0] is not None
    assert out[1] == (None, "too_short")


def test_exact_hash_ignores_whitespace() -> None:
    assert exact_hash("a  b\nc") == exact_hash("a b c")
    assert exact_hash("a b c") != exact_hash("a b d")


def test_minhash_estimates_jaccard() -> None:
    hasher = MinHasher(num_perm=256)
    a = {f"w{i}".encode() for i in range(100)}
    b = {f"w{i}".encode() for i in range(50, 150)}  # Jaccard = 50 / 150 = 0.333
    est = estimate_jaccard(hasher.signature(a), hasher.signature(b))
    assert abs(est - 1 / 3) < 0.08
    assert estimate_jaccard(hasher.signature(a), hasher.signature(a)) == 1.0


def test_lsh_collision_curve_and_query() -> None:
    idx = LSHIndex(num_perm=128, bands=16)  # r = 8
    assert idx.collision_probability(0.9) > 0.9
    assert idx.collision_probability(0.3) < 0.01
    hasher = MinHasher(128)
    base = shingles(GOOD_EN)
    idx.insert(0, hasher.signature(base))
    near = shingles(GOOD_EN.replace("lazy", "sleepy"))  # ほぼ同じ
    far = shingles(GOOD_JA)
    assert 0 in idx.query(hasher.signature(near))
    assert idx.query(hasher.signature(far)) == set()


def test_deduplicate_removes_exact_and_near_duplicates() -> None:
    # 語がすべて異なる長めの文書(shingle が多く、1 語の違いが Jaccard に小さく効く)
    long_en = " ".join(f"token{i}" for i in range(200))
    docs = [
        long_en,
        long_en,  # 完全一致
        long_en.replace("token100", "changed"),  # 1 語違い:5-gram が 5 個変わるだけ → J ≈ 0.95
        GOOD_JA,
        GOOD_JA.replace("猫", "犬"),  # 文字 n-gram でほぼ同じ → 近似重複
        "Completely different content about numerical linear algebra and matrix factorizations "
        * 3,
    ]
    results = list(deduplicate(docs, threshold=0.8))
    reasons = [r for _, r in results]
    assert reasons[0] == "kept"
    assert reasons[1] == "exact_dup"
    assert reasons[2] == "near_dup"
    assert reasons[3] == "kept"
    assert reasons[4] == "near_dup"
    assert reasons[5] == "kept"
    assert sum(1 for t, _ in results if t is not None) == 3


def test_shingles_fallback_to_chars_for_japanese() -> None:
    s = shingles("吾輩は猫である。名前はまだ無い。", n=3)
    assert "吾輩は".encode() in s
    assert all(isinstance(x, bytes) for x in s)
    assert isinstance(MinHasher(16).signature(s), np.ndarray)
