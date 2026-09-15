"""チャットテンプレート(ChatML 形式)と loss マスク(Phase 8)。

    <|im_start|>system\\n{content}<|im_end|>\\n
    <|im_start|>user\\n{content}<|im_end|>\\n
    <|im_start|>assistant\\n{content}<|im_end|>\\n

SFT では **assistant の発話(と、その直後の <|im_end|>)だけ** を loss の対象にする。
user の発話まで学習させると「質問を生成する」ことに容量を使い、しかも評価と無関係。
<|im_end|> を対象に含めるのは「ここで喋り終える」ことを学ばせるため(生成時の停止トークン)。

トークン化は役割ごとの断片単位で行い、断片を連結する。全文をまとめて BPE すると断片の境界で
トークンが変わりうるが、学習と推論で同じ関数を使えば整合する。特殊トークンは常に単独のトークン。
"""

from __future__ import annotations

from typing import TypedDict

from myllm.tokenizer.bpe import BPETokenizer
from myllm.tokenizer.special import ENDOFTEXT, IM_END, IM_START, THINK_END, THINK_START

ROLES = ("system", "user", "assistant")
# assistant の発話内で特殊トークンとして扱うもの(Phase 10 の思考タグ)。
# user 側は "none":入力に <|im_end|> と書かれても会話構造を壊させない
ASSISTANT_SPECIAL = {THINK_START, THINK_END}


class Message(TypedDict):
    role: str
    content: str


def render(messages: list[Message], add_generation_prompt: bool = False) -> str:
    """会話を 1 本の文字列にする。add_generation_prompt=True なら末尾に assistant の開始タグを付ける(推論用)。"""
    parts = []
    for m in messages:
        if m["role"] not in ROLES:
            raise ValueError(f"未知の role: {m['role']}")
        parts.append(f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n")
    if add_generation_prompt:
        parts.append(f"{IM_START}assistant\n")
    return "".join(parts)


def tokenize_with_mask(
    tok: BPETokenizer, messages: list[Message], max_len: int | None = None, append_eot: bool = False
) -> tuple[list[int], list[int]]:
    """(token ids, loss mask) を返す。mask は assistant の content と直後の <|im_end|> で 1、他は 0。

    assistant の content 内の <|think|> / <|/think|> は特殊トークンにする(Phase 10 の reasoning SFT)。
    user の content は特殊トークンを解釈しない。

    max_len を超えたら末尾を切る(assistant の途中で切れることもある。Phase 8 では 6,000 文字以下の
    会話だけ使うので、seq 1024 ではほとんど切れない)。
    """
    im_start, im_end = tok.special_tokens[IM_START], tok.special_tokens[IM_END]
    newline = tok.encode("\n")
    ids: list[int] = []
    mask: list[int] = []

    def add(seq: list[int], m: int) -> None:
        ids.extend(seq)
        mask.extend([m] * len(seq))

    for msg in messages:
        if msg["role"] not in ROLES:
            raise ValueError(f"未知の role: {msg['role']}")
        is_assistant = msg["role"] == "assistant"
        add([im_start], 0)
        add(tok.encode(msg["role"] + "\n", allowed_special="none"), 0)
        allowed = ASSISTANT_SPECIAL if is_assistant else "none"
        add(tok.encode(msg["content"], allowed_special=allowed), 1 if is_assistant else 0)
        add([im_end], 1 if is_assistant else 0)
        add(newline, 0)
    if append_eot:
        add([tok.special_tokens[ENDOFTEXT]], 0)
    if max_len is not None:
        ids, mask = ids[:max_len], mask[:max_len]
    return ids, mask


def generation_prompt_ids(tok: BPETokenizer, messages: list[Message]) -> list[int]:
    """推論用:会話 + assistant の開始タグまでのトークン列。"""
    ids, _ = tokenize_with_mask(tok, messages)
    ids.append(tok.special_tokens[IM_START])
    ids.extend(tok.encode("assistant\n", allowed_special="none"))
    return ids
