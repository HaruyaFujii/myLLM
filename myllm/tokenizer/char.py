"""文字語彙(Phase 2 用の最も単純な Tokenizer)。

1 文字 = 1 トークン。コーパスに出てきた文字を並べて ID を振るだけ。
Phase 3 で BPE に置き換えるが、encode / decode / vocab_size の API は同じ形にしておく。
"""

from __future__ import annotations

import json
from pathlib import Path


class CharVocab:
    def __init__(self, chars: list[str]) -> None:
        self.itos = list(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.itos)}

    @classmethod
    def from_text(cls, text: str) -> CharVocab:
        # sorted で決定的な順序にする(seed に依存しない)
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.itos, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> CharVocab:
        return cls(json.loads(path.read_text(encoding="utf-8")))
