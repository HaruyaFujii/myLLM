"""byte-level BPE Tokenizer(学習用実装)。

Byte Pair Encoding(Sennrich et al. 2016)を、GPT-2 と同じ「UTF-8 バイト列」に対して行う。
  - 初期語彙は 0〜255 の 256 バイト。どんな文字列も必ず表現できる(未知語がない)。
  - 学習:最も頻繁に隣り合うトークンの組を 1 つの新トークンに置き換える、を繰り返す。
  - 符号化:学習したマージを、学習した順(rank)に適用する。

高速化の工夫(アルゴリズムは同じ、計算の重複を省くだけ):
  1. 同じチャンク(単語)はまとめて数える。"the" が 10 万回あっても処理は 1 回。
  2. ペア頻度は毎回数え直さず、マージで変わった分だけ増減させる(増分更新)。
  3. 最頻ペアは、古い値が残っていてもよい遅延削除つきのヒープで取り出す。

それでも純 Python なので、HF tokenizers(Rust)より 2〜3 桁遅い。数十 MB までの学習用。
理論と実験は notes/phase03_tokenizer.md を参照。
"""

from __future__ import annotations

import heapq
import json
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import regex

from myllm.tokenizer.pretokenize import GPT4_SPLIT_PATTERN
from myllm.tokenizer.special import SPECIAL_TOKENS, special_token_ids

Pair = tuple[int, int]
N_BYTES = 256


def merge_pair(ids: list[int], pair: Pair, new_id: int) -> list[int]:
    """ids の中で pair が隣り合っている箇所をすべて new_id に置き換える。"""
    out: list[int] = []
    i = 0
    n = len(ids)
    a, b = pair
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(
        self,
        merges: dict[Pair, int],
        pattern: str = GPT4_SPLIT_PATTERN,
        special_tokens: dict[str, int] | None = None,
    ) -> None:
        # merges は「(a, b) → 新 ID」を学習順に並べた辞書。順序 = rank(小さいほど先に適用)
        self.merges = merges
        self.pattern = pattern
        self._regex = regex.compile(pattern)
        self.special_tokens = special_tokens or {}
        self._inverse_special = {i: tok for tok, i in self.special_tokens.items()}
        self.vocab: dict[int, bytes] = self._build_vocab()
        # 特殊トークンの文字列を見つけるための正規表現(長いものを先に試す)
        self._special_regex = (
            regex.compile(
                "("
                + "|".join(
                    regex.escape(t) for t in sorted(self.special_tokens, key=len, reverse=True)
                )
                + ")"
            )
            if self.special_tokens
            else None
        )
        self._encode_chunk_cached = lru_cache(maxsize=1 << 16)(self._encode_chunk)

    # ------------------------------------------------------------------
    # 語彙
    # ------------------------------------------------------------------

    def _build_vocab(self) -> dict[int, bytes]:
        """ID → バイト列。マージを学習順にたどると各トークンの中身が決まる。"""
        vocab = {i: bytes([i]) for i in range(N_BYTES)}
        for (a, b), idx in self.merges.items():
            vocab[idx] = vocab[a] + vocab[b]
        return vocab

    @property
    def base_vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special_tokens)

    def token_bytes(self, idx: int) -> bytes:
        if idx in self.vocab:
            return self.vocab[idx]
        if idx in self._inverse_special:
            return self._inverse_special[idx].encode("utf-8")
        raise KeyError(f"未知のトークン ID: {idx}")

    # ------------------------------------------------------------------
    # 符号化 / 復号
    # ------------------------------------------------------------------

    def _encode_chunk(self, chunk: bytes) -> tuple[int, ...]:
        """1 チャンクのバイト列にマージを rank 順に適用する。

        毎回「今の列に含まれるペアの中で rank が最小のもの」を探して 1 つマージする。
        学習時と同じ順序でマージを適用することが、符号化が学習と整合する条件。
        """
        ids = list(chunk)
        while len(ids) >= 2:
            pairs = set(zip(ids, ids[1:], strict=False))
            best = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
            if best not in self.merges:
                break
            ids = merge_pair(ids, best, self.merges[best])
        return tuple(ids)

    def encode_ordinary(self, text: str) -> list[int]:
        """特殊トークンを解釈せず、純粋に BPE で符号化する。"""
        ids: list[int] = []
        for chunk in self._regex.findall(text):
            ids.extend(self._encode_chunk_cached(chunk.encode("utf-8")))
        return ids

    def encode(self, text: str, allowed_special: str | set[str] = "all") -> list[int]:
        """符号化。allowed_special="all" なら特殊トークン文字列をその ID に置き換える。

        ユーザー入力に "<|endoftext|>" と書かれていても特殊トークンにしたくない場合は "none" を使う。
        集合を渡すと **その特殊トークンだけ** を ID にし、他の特殊トークン文字列は普通の文字として
        符号化する(Phase 10:assistant の発話内の <|think|> は特殊トークンにしたいが、
        <|im_end|> や <|endoftext|> が本文に紛れ込んでも構造を壊させない)。
        """
        if allowed_special == "none" or self._special_regex is None:
            return self.encode_ordinary(text)
        allowed = self.special_tokens.keys() if allowed_special == "all" else allowed_special
        ids: list[int] = []
        for part in self._special_regex.split(text):
            if not part:
                continue
            if part in allowed:
                ids.append(self.special_tokens[part])
            else:
                ids.extend(self.encode_ordinary(part))
        return ids

    def decode(self, ids: list[int]) -> str:
        """ID 列 → バイト列を連結 → UTF-8 として復号。

        トークン境界がマルチバイト文字の途中にあってもよい(連結してから復号するので)。
        壊れたバイト列は U+FFFD(�)に置き換える。
        """
        data = b"".join(self.token_bytes(i) for i in ids)
        return data.decode("utf-8", errors="replace")

    # ------------------------------------------------------------------
    # 学習
    # ------------------------------------------------------------------

    @classmethod
    def train(
        cls,
        text: str,
        vocab_size: int,
        pattern: str = GPT4_SPLIT_PATTERN,
        special_tokens: list[str] | None = SPECIAL_TOKENS,
        verbose: bool = False,
    ) -> BPETokenizer:
        """テキストから vocab_size − 256 個のマージを学習する。

        vocab_size は BPE 語彙(バイト + マージ)のサイズ。特殊トークンはその後ろに追加される。
        """
        if vocab_size < N_BYTES:
            raise ValueError("vocab_size は 256 以上")
        n_merges = vocab_size - N_BYTES
        t0 = time.perf_counter()

        # 1. pre-tokenize して、同じチャンクをまとめて数える
        chunk_counts = Counter(regex.findall(pattern, text))
        words: list[list[int]] = [list(c.encode("utf-8")) for c in chunk_counts]
        counts: list[int] = list(chunk_counts.values())
        if verbose:
            total = sum(len(w) * c for w, c in zip(words, counts, strict=True))
            print(f"[bpe] chunks: {sum(counts):,} total / {len(words):,} unique, bytes: {total:,}")

        # 2. ペア頻度と「そのペアを含むチャンクの索引」を作る
        pair_counts: dict[Pair, int] = defaultdict(int)
        pair_to_words: dict[Pair, set[int]] = defaultdict(set)
        for wi, (w, c) in enumerate(zip(words, counts, strict=True)):
            for p in zip(w, w[1:], strict=False):
                pair_counts[p] += c
                pair_to_words[p].add(wi)

        # 3. 最頻ペアを取り出すヒープ(Python の heapq は最小ヒープなので符号を反転)
        #    頻度が変わったペアは新しいエントリを push し、pop 時に古いエントリを捨てる(遅延削除)
        heap: list[tuple[int, Pair]] = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        merges: dict[Pair, int] = {}
        for i in range(n_merges):
            # 有効なエントリ(現在の頻度と一致するもの)が出るまで pop する
            pair: Pair | None = None
            while heap:
                neg_c, cand = heapq.heappop(heap)
                if pair_counts.get(cand, 0) == -neg_c and -neg_c > 0:
                    pair = cand
                    break
            if pair is None:
                if verbose:
                    print(f"[bpe] マージ候補が尽きた({i} 回で終了)")
                break
            new_id = N_BYTES + i
            merges[pair] = new_id
            if verbose and (i < 10 or (i + 1) % 1000 == 0):
                tok = (cls._bytes_of(pair, merges, {}) or b"").decode("utf-8", errors="replace")
                print(
                    f"[bpe] merge {i + 1:5d}/{n_merges}: {pair} -> {new_id}  count={pair_counts[pair]:,}  {tok!r}  {time.perf_counter() - t0:.1f}s"
                )

            # 4. 増分更新:このペアを含むチャンクだけを書き換え、ペア頻度を増減させる
            touched: set[Pair] = set()
            for wi in list(pair_to_words[pair]):
                w = words[wi]
                c = counts[wi]
                for p in zip(w, w[1:], strict=False):  # 古いペアの寄与を引く
                    pair_counts[p] -= c
                    pair_to_words[p].discard(wi)
                    touched.add(p)
                w = merge_pair(w, pair, new_id)
                words[wi] = w
                for p in zip(w, w[1:], strict=False):  # 新しいペアの寄与を足す
                    pair_counts[p] += c
                    pair_to_words[p].add(wi)
                    touched.add(p)
            for p in touched:
                if pair_counts[p] <= 0:
                    pair_counts.pop(p, None)
                    pair_to_words.pop(p, None)
                else:
                    heapq.heappush(heap, (-pair_counts[p], p))
            pair_counts.pop(pair, None)
            pair_to_words.pop(pair, None)

        if verbose:
            print(f"[bpe] done: {len(merges)} merges in {time.perf_counter() - t0:.1f}s")
        specials = special_token_ids(N_BYTES + len(merges)) if special_tokens else {}
        if special_tokens and list(specials) != list(special_tokens):
            specials = {tok: N_BYTES + len(merges) + i for i, tok in enumerate(special_tokens)}
        return cls(merges, pattern, specials)

    @staticmethod
    def _bytes_of(pair: Pair, merges: dict[Pair, int], _cache: dict) -> bytes | None:
        """verbose 表示用:マージ結果のバイト列を復元する。"""
        inv = {idx: p for p, idx in merges.items()}

        def expand(i: int) -> bytes:
            if i < N_BYTES:
                return bytes([i])
            a, b = inv[i]
            return expand(a) + expand(b)

        try:
            return expand(pair[0]) + expand(pair[1])
        except KeyError:
            return None

    # ------------------------------------------------------------------
    # 保存 / 読み込み
    # ------------------------------------------------------------------

    def save(self, path: Path) -> None:
        data = {
            "format": "myllm-bpe-v1",
            "pattern": self.pattern,
            "merges": [[a, b] for (a, b) in self.merges],  # 学習順。ID は 256 + index
            "special_tokens": self.special_tokens,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BPETokenizer:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("format") != "myllm-bpe-v1":
            raise ValueError(f"未知の形式: {data.get('format')}")
        merges = {(a, b): N_BYTES + i for i, (a, b) in enumerate(data["merges"])}
        return cls(merges, data["pattern"], dict(data["special_tokens"]))
