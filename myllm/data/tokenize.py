"""JSONL の文書を符号化し、uint16 の連結トークン列(.bin、memmap で読む)に保存する。

Phase 5〜6 の学習データ形式:
  - 全文書のトークンを 1 本の配列に連結し、文書の間に <|endoftext|> を挟む
  - 語彙 32,808 < 65,536 なので uint16 で足りる(1 トークン 2 バイト。1B トークンで 2GB)
  - 文書単位で val_fraction を val に回す(Phase 2 で学んだ「分割は文書単位」)

符号化は自作 BPE と一致が保証された HF tokenizers 版(`hf_bridge`)を使う(CLAUDE.md §4 の実用実装)。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from myllm.tokenizer.bpe import BPETokenizer
from myllm.tokenizer.hf_bridge import to_hf_tokenizer
from myllm.tokenizer.special import ENDOFTEXT

TOKEN_DTYPE = np.uint16


def _iter_jsonl_texts(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)["text"]


def tokenize_jsonl_to_bin(
    jsonl_path: Path,
    out_dir: Path,
    tokenizer_path: Path,
    val_fraction: float = 0.01,
    seed: int = 0,
    batch_size: int = 1_000,
) -> dict:
    """1 つの JSONL を train / val の .bin に変換し、統計を返す(meta.json にも追記する)。"""
    tok = BPETokenizer.load(tokenizer_path)
    hf = to_hf_tokenizer(tok)
    eot = tok.special_tokens[ENDOFTEXT]
    if tok.vocab_size > np.iinfo(TOKEN_DTYPE).max + 1:
        raise ValueError("語彙が uint16 に収まらない")

    slug = jsonl_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path, val_path = out_dir / f"{slug}_train.bin", out_dir / f"{slug}_val.bin"
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    n_docs = n_bytes = 0
    n_tokens = {"train": 0, "val": 0}

    with train_path.open("wb") as f_train, val_path.open("wb") as f_val:
        batch: list[str] = []

        def flush() -> None:
            nonlocal n_docs, n_bytes
            if not batch:
                return
            encodings = hf.encode_batch(batch)  # Rust 側でマルチスレッド
            for text, enc in zip(batch, encodings, strict=True):
                ids = np.asarray([*enc.ids, eot], dtype=TOKEN_DTYPE)  # 文書末に <|endoftext|>
                split = "val" if rng.random() < val_fraction else "train"
                (f_val if split == "val" else f_train).write(ids.tobytes())
                n_tokens[split] += len(ids)
                n_docs += 1
                n_bytes += len(text.encode("utf-8"))
            batch.clear()

        for text in _iter_jsonl_texts(jsonl_path):
            batch.append(text)
            if len(batch) >= batch_size:
                flush()
                if n_docs % (batch_size * 50) == 0:
                    print(
                        f"  [{slug}] {n_docs:,} docs, {sum(n_tokens.values()) / 1e6:.1f}M tokens, {time.perf_counter() - t0:.0f}s"
                    )
        flush()

    total = sum(n_tokens.values())
    stats = {
        "slug": slug,
        "n_docs": n_docs,
        "n_tokens_train": n_tokens["train"],
        "n_tokens_val": n_tokens["val"],
        "n_bytes": n_bytes,
        "bytes_per_token": n_bytes / max(total - n_docs, 1),  # <|endoftext|> を除いた圧縮率
        "train_path": str(train_path),
        "val_path": str(val_path),
        "tokenizer": str(tokenizer_path),
        "dtype": TOKEN_DTYPE.__name__,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta[slug] = stats
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def load_bin(path: Path) -> np.memmap:
    """.bin を読み込み専用の memmap として開く(ファイル全体をメモリに載せない)。"""
    return np.memmap(path, dtype=TOKEN_DTYPE, mode="r")
