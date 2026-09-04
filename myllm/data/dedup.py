"""重複除去(Phase 6、学習用実装):exact hash と MinHash + LSH(近似重複)。

なぜ必要か:Web には同じ文章のコピーが大量にある。重複を学習すると
  (1) その文を丸暗記して同じ文を生成しやすくなる、(2) 実効的なデータ量が減る。
FineWeb / Dolma などの現代的なコーパスは必ず近似重複除去をしている。

完全一致は SHA-1 で十分。近似重複(数語違い・引用の追加など)は MinHash で検出する。

MinHash(Broder 1997):
  文書を n-gram(shingle)の集合 S とみなす。ハッシュ関数 h をランダムに選ぶと、
  min_{s∈S} h(s) が 2 文書で一致する確率 = Jaccard 類似度 |A∩B| / |A∪B|。
  k 個のハッシュで min を取れば、一致した個数 / k が Jaccard の推定値になる。
LSH(banding):
  k 個の署名を b 個のバンド(各 r 個)に分け、いずれかのバンドが完全一致した文書対だけを候補にする。
  1 対 1 で比べると O(N²) の比較が、バンドの一致でバケットに落とすので O(N) になる。
  候補になる確率は 1 − (1 − J^r)^b で、J のしきい値付近で急に立ち上がる S 字になる。
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np

_MERSENNE_PRIME = (1 << 61) - 1
_MAX_HASH = (1 << 32) - 1


def exact_hash(text: str) -> str:
    """空白を正規化した上での完全一致判定用ハッシュ。"""
    return hashlib.sha1(" ".join(text.split()).encode("utf-8")).hexdigest()


def shingles(text: str, n: int = 5) -> set[bytes]:
    """単語 n-gram の集合。日本語(空白なし)は文字 n-gram にフォールバックする。"""
    words = text.split()
    if len(words) >= 3 * n:
        return {" ".join(words[i : i + n]).encode("utf-8") for i in range(len(words) - n + 1)}
    chars = "".join(text.split())
    return {chars[i : i + n].encode("utf-8") for i in range(max(len(chars) - n + 1, 1))}


@dataclass
class MinHasher:
    """k 個のハッシュ関数 h_i(x) = (a_i · x + b_i) mod p を持つ。"""

    num_perm: int = 128
    seed: int = 0

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        self.a = rng.integers(1, _MERSENNE_PRIME, size=self.num_perm, dtype=np.uint64)
        self.b = rng.integers(0, _MERSENNE_PRIME, size=self.num_perm, dtype=np.uint64)

    def signature(self, items: set[bytes]) -> np.ndarray:
        """各ハッシュ関数についての最小値。形 (num_perm,)、uint32。"""
        if not items:
            return np.full(self.num_perm, _MAX_HASH, dtype=np.uint32)
        # 各 shingle を 32bit 整数にしてから k 通りの線形ハッシュを一括計算(numpy でベクトル化)
        base = np.fromiter(
            (struct.unpack("<I", hashlib.sha1(s).digest()[:4])[0] for s in items),
            dtype=np.uint64,
            count=len(items),
        )
        # (n_items, num_perm):オーバーフローを避けるため object ではなく uint64 の範囲で mod を取る
        hashed = (base[:, None] * self.a[None, :] + self.b[None, :]) % _MERSENNE_PRIME
        return (hashed.min(axis=0) & _MAX_HASH).astype(np.uint32)


def estimate_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    return float(np.mean(sig_a == sig_b))


class LSHIndex:
    """バンド化 LSH。同じバンドの値を持つ文書を同じバケットに入れる。"""

    def __init__(self, num_perm: int = 128, bands: int = 16) -> None:
        if num_perm % bands != 0:
            raise ValueError("num_perm は bands で割り切れる必要がある")
        self.bands = bands
        self.rows = num_perm // bands
        self.buckets: list[dict[bytes, list[int]]] = [{} for _ in range(bands)]

    def _band_keys(self, sig: np.ndarray) -> Iterator[bytes]:
        for b in range(self.bands):
            yield sig[b * self.rows : (b + 1) * self.rows].tobytes()

    def query(self, sig: np.ndarray) -> set[int]:
        """いずれかのバンドが一致する既登録文書の ID。"""
        found: set[int] = set()
        for b, key in enumerate(self._band_keys(sig)):
            found.update(self.buckets[b].get(key, ()))
        return found

    def insert(self, doc_id: int, sig: np.ndarray) -> None:
        for b, key in enumerate(self._band_keys(sig)):
            self.buckets[b].setdefault(key, []).append(doc_id)

    def collision_probability(self, jaccard: float) -> float:
        """類似度 J の文書対が候補になる確率 1 − (1 − J^r)^b。"""
        return 1.0 - (1.0 - jaccard**self.rows) ** self.bands


@dataclass
class DedupStats:
    total: int = 0
    exact_dups: int = 0
    near_dups: int = 0

    @property
    def kept(self) -> int:
        return self.total - self.exact_dups - self.near_dups


def deduplicate(
    texts: Iterable[str],
    num_perm: int = 128,
    bands: int = 16,
    threshold: float = 0.8,
    ngram: int = 5,
) -> Iterator[tuple[str | None, str]]:
    """文書を順に見て、重複なら (None, 理由)、新規なら (text, "kept") を返す。

    候補(LSH のバケット一致)に対して署名の一致率で Jaccard を推定し、threshold 以上なら近似重複とする。
    バケット一致だけで落とすと偽陽性が多いので、この 2 段階にする。
    """
    seen_exact: set[str] = set()
    hasher = MinHasher(num_perm)
    index = LSHIndex(num_perm, bands)
    signatures: list[np.ndarray] = []
    for text in texts:
        h = exact_hash(text)
        if h in seen_exact:
            yield None, "exact_dup"
            continue
        sig = hasher.signature(shingles(text, ngram))
        is_near = any(estimate_jaccard(sig, signatures[c]) >= threshold for c in index.query(sig))
        if is_near:
            yield None, "near_dup"
            continue
        seen_exact.add(h)
        index.insert(len(signatures), sig)
        signatures.append(sig)
        yield text, "kept"
