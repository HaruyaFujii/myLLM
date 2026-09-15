"""カウントタスク(Phase 10)。文字数・単語数・特定文字の出現回数。

**Tokenizer が苦手な種類の問題**。BPE は複数文字を 1 トークンにまとめるので、
モデルは「文字」を直接見ていない。数えるには一度ばらす必要があり、思考過程の効果が出やすい
(Phase 3 の「数字を 1 桁ずつ分割する Tokenizer は算術に有利か」という仮説と同じ筋)。
"""

from __future__ import annotations

import numpy as np

from myllm.posttrain.tasks.base import Lang, ReasoningTask

WORDS_EN = [
    "apple",
    "river",
    "mountain",
    "silent",
    "orange",
    "planet",
    "garden",
    "window",
    "letter",
    "summer",
    "yellow",
    "bridge",
    "candle",
    "forest",
    "market",
    "puzzle",
]
WORDS_JA = [
    "りんご",
    "かわ",
    "やま",
    "しずか",
    "みかん",
    "ほし",
    "にわ",
    "まど",
    "てがみ",
    "なつ",
    "きいろ",
    "はし",
    "ろうそく",
    "もり",
    "いちば",
    "ぱずる",
]


def _count_letter(word: str, ch: str, lang: Lang) -> str:
    positions = [i + 1 for i, c in enumerate(word) if c == ch]
    spelled = " ".join(word)
    if lang == "en":
        where = ", ".join(f"position {p}" for p in positions) if positions else "nowhere"
        return f"Spell it out: {spelled}. '{ch}' appears at {where}. Count: {len(positions)}."
    where = "、".join(f"{p} 文字目" for p in positions) if positions else "なし"
    return f"1 文字ずつ: {spelled}。「{ch}」があるのは {where}。個数: {len(positions)}。"


def generate(n: int, rng: np.random.Generator, lang: Lang) -> list[ReasoningTask]:
    words = WORDS_EN if lang == "en" else WORDS_JA
    out = []
    for i in range(n):
        kind = str(rng.choice(["letters", "occurrences", "words"]))
        if kind == "words":
            k = int(rng.integers(3, 7))
            picked = [words[int(j)] for j in rng.integers(0, len(words), size=k)]
            sentence = " ".join(picked) if lang == "en" else "、".join(picked)
            prompt = (
                f'How many words are in this list: "{sentence}"?'
                if lang == "en"
                else f"次の並びにいくつ語がありますか。「{sentence}」"
            )
            listed = ", ".join(f"{j + 1}. {w}" for j, w in enumerate(picked))
            thought = (
                f"Count them one by one: {listed}. Total: {k}."
                if lang == "en"
                else f"1 つずつ数える: {listed}。合計: {k}。"
            )
            answer = str(k)
        else:
            word = words[int(rng.integers(0, len(words)))]
            if kind == "letters":
                prompt = (
                    f'How many letters are in the word "{word}"?'
                    if lang == "en"
                    else f"「{word}」は何文字ですか。"
                )
                spelled = " ".join(word)
                thought = (
                    f"Spell it out: {spelled}. That is {len(word)} letters."
                    if lang == "en"
                    else f"1 文字ずつ: {spelled}。{len(word)} 文字。"
                )
                answer = str(len(word))
            else:
                ch = word[int(rng.integers(0, len(word)))]
                prompt = (
                    f'How many times does "{ch}" appear in "{word}"?'
                    if lang == "en"
                    else f"「{word}」に「{ch}」はいくつ出てきますか。"
                )
                thought = _count_letter(word, ch, lang)
                answer = str(word.count(ch))
        out.append(
            ReasoningTask(
                id=f"count-{lang}-{i:05d}",
                category="counting",
                lang=lang,
                prompt=prompt,
                answer=answer,
                thought=thought,
                meta={"kind": kind},
            )
        )
    return out
