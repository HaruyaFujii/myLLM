"""算術タスク(Phase 10)。1〜3 桁の加減乗。

思考過程は筆算の手順をテンプレートで書く。**桁ごとに分けて書くのは、Phase 7 で
「算術の正答率が 0%」だった原因が「桁上がりの規則を学べていない」ことだったから**
(`notes/phase07_evaluation.md`)。手順を明示すれば学べる可能性がある、というのが
この Phase の仮説。
"""

from __future__ import annotations

import numpy as np

from myllm.posttrain.tasks.base import Lang, ReasoningTask

OPS = {"+": "たす", "-": "ひく", "*": "かける"}


def _thought_add(a: int, b: int, lang: Lang) -> str:
    """繰り上がりを見せる加算の手順。"""
    ones = (a % 10) + (b % 10)
    carry = ones // 10
    rest = (a // 10) * 10 + (b // 10) * 10
    if lang == "en":
        lines = [f"Ones: {a % 10} + {b % 10} = {ones}."]
        if carry:
            lines.append(f"That carries {carry}.")
        lines.append(f"Rest: {a // 10 * 10} + {b // 10 * 10} = {rest}.")
        lines.append(f"Total: {rest} + {ones} = {a + b}.")
    else:
        lines = [f"一の位: {a % 10} + {b % 10} = {ones}。"]
        if carry:
            lines.append(f"{carry} 繰り上がる。")
        lines.append(f"残り: {a // 10 * 10} + {b // 10 * 10} = {rest}。")
        lines.append(f"合計: {rest} + {ones} = {a + b}。")
    return " ".join(lines)


def _thought_sub(a: int, b: int, lang: Lang) -> str:
    """繰り下がりを見せる減算の手順。一の位で足りなければ十の位から 10 借りる。"""
    ones_a, ones_b = a % 10, b % 10
    tens_a, tens_b = (a // 10) * 10, (b // 10) * 10
    borrow = ones_a < ones_b
    if borrow:
        ones = 10 + ones_a - ones_b
        tens = tens_a - 10 - tens_b
    else:
        ones = ones_a - ones_b
        tens = tens_a - tens_b
    if lang == "en":
        if borrow:
            lines = [
                f"Ones: {ones_a} < {ones_b}, so borrow 10: {10 + ones_a} - {ones_b} = {ones}.",
                f"Rest: {tens_a - 10} - {tens_b} = {tens}.",
            ]
        else:
            lines = [f"Ones: {ones_a} - {ones_b} = {ones}.", f"Rest: {tens_a} - {tens_b} = {tens}."]
        lines.append(f"Total: {tens} + {ones} = {a - b}.")
        return " ".join(lines)
    if borrow:
        lines = [
            f"一の位: {ones_a} < {ones_b} なので 10 借りる: {10 + ones_a} - {ones_b} = {ones}。",
            f"残り: {tens_a - 10} - {tens_b} = {tens}。",
        ]
    else:
        lines = [f"一の位: {ones_a} - {ones_b} = {ones}。", f"残り: {tens_a} - {tens_b} = {tens}。"]
    lines.append(f"合計: {tens} + {ones} = {a - b}。")
    return " ".join(lines)


def _thought_mul(a: int, b: int, lang: Lang) -> str:
    """分配法則で分けて見せる。

    **2 桁の側を分解する。** b が 1 桁のときに b を分けても手順にならない(64 × 7 で
    「7 = 0 + 7」は無意味)ので、その場合は a を分ける(60 × 7 と 4 × 7)。
    どちらも 1 桁なら分解せず九九として書く。
    """
    split, other, sym = (b, a, "x") if b >= 10 else (a, b, "x")
    if lang == "ja":
        sym = "×"
    tens, ones = (split // 10) * 10, split % 10
    if tens == 0:
        return f"{a} {sym} {b} = {a * b}." if lang == "en" else f"{a} {sym} {b} = {a * b}。"
    p1, p2 = other * tens, other * ones
    if lang == "en":
        parts = [f"Split {split} into {tens} + {ones}.", f"{other} {sym} {tens} = {p1}."]
        if ones:
            parts += [f"{other} {sym} {ones} = {p2}.", f"Sum: {p1} + {p2} = {a * b}."]
        else:
            parts.append(f"So {a} {sym} {b} = {a * b}.")
        return " ".join(parts)
    parts = [f"{split} を {tens} + {ones} に分ける。", f"{other} {sym} {tens} = {p1}。"]
    if ones:
        parts += [f"{other} {sym} {ones} = {p2}。", f"合計: {p1} + {p2} = {a * b}。"]
    else:
        parts.append(f"よって {a} {sym} {b} = {a * b}。")
    return "".join(parts)


def generate(
    n: int, rng: np.random.Generator, lang: Lang, max_digits: int = 2
) -> list[ReasoningTask]:
    """加減乗を混ぜて n 問。桁数は 1〜max_digits。"""
    hi = 10**max_digits - 1
    out = []
    for i in range(n):
        op = str(rng.choice(["+", "-", "*"]))
        if op == "*":
            a, b = int(rng.integers(2, min(hi, 99) + 1)), int(rng.integers(2, 13))
        else:
            a, b = int(rng.integers(1, hi + 1)), int(rng.integers(1, hi + 1))
            if op == "-" and b > a:
                a, b = b, a  # 負の数は扱わない(Tokenizer と形式が複雑になる)
        answer = {"+": a + b, "-": a - b, "*": a * b}[op]
        sym = "×" if op == "*" and lang == "ja" else ("x" if op == "*" else op)
        prompt = f"What is {a} {sym} {b}?" if lang == "en" else f"{a} {sym} {b} はいくつですか。"
        thought = {"+": _thought_add, "-": _thought_sub, "*": _thought_mul}[op](a, b, lang)
        out.append(
            ReasoningTask(
                id=f"arith-{lang}-{i:05d}",
                category="arithmetic",
                lang=lang,
                prompt=prompt,
                answer=str(answer),
                thought=thought,
                meta={"op": op, "a": a, "b": b},
            )
        )
    return out
