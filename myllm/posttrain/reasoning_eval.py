"""held-out の検証可能タスクで、正答率・形式遵守率・応答長を測る(Phase 10)。

greedy(temperature 0)でチャット形式のまま生成し、`format.parse` で最終回答を取り出して
`verify_exact` で採点する。カテゴリごとに集計する。`logic` は学習に使っていないので汎化の指標。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass

from myllm.inference.generate import generate_tokens
from myllm.posttrain.chat_template import generation_prompt_ids
from myllm.posttrain.format import parse
from myllm.posttrain.tasks.base import ReasoningTask, verify_exact
from myllm.tokenizer.bpe import BPETokenizer
from myllm.tokenizer.special import ENDOFTEXT, IM_END


@dataclass
class ReasoningResult:
    task_id: str
    category: str
    lang: str
    response: str
    prediction: str
    correct: bool
    well_formed: bool
    n_tokens: int


def solve(model, tok: BPETokenizer, task: ReasoningTask, max_new_tokens: int) -> ReasoningResult:
    prompt_ids = generation_prompt_ids(tok, [{"role": "user", "content": task.prompt}])
    stop = {tok.special_tokens[IM_END], tok.special_tokens[ENDOFTEXT]}
    out = list(generate_tokens(model, prompt_ids, max_new_tokens, temperature=0.0, stop_ids=stop))
    text = tok.decode(out)
    parsed = parse(text)
    return ReasoningResult(
        task_id=task.id,
        category=task.category,
        lang=task.lang,
        response=text,
        prediction=parsed.answer,
        correct=verify_exact(parsed.answer, task.answer),
        well_formed=parsed.well_formed,
        n_tokens=len(out),
    )


def summarize(results: list[ReasoningResult]) -> dict:
    """カテゴリごと(と全体 "all")の正答率・形式遵守率・平均応答長・件数。"""
    by_cat: dict[str, list[ReasoningResult]] = defaultdict(list)
    for r in results:
        by_cat[r.category].append(r)
        by_cat["all"].append(r)
    summary = {}
    for cat, rs in by_cat.items():
        n = len(rs)
        summary[cat] = {
            "n": n,
            "accuracy": sum(r.correct for r in rs) / n,
            "format_rate": sum(r.well_formed for r in rs) / n,
            "mean_tokens": sum(r.n_tokens for r in rs) / n,
        }
    return summary


def evaluate_reasoning(
    model,
    tok: BPETokenizer,
    tasks: list[ReasoningTask],
    max_new_tokens: int = 256,
    progress_every: int = 0,
) -> dict:
    results = []
    for i, task in enumerate(tasks, 1):
        results.append(solve(model, tok, task, max_new_tokens))
        if progress_every and i % progress_every == 0:
            acc = sum(r.correct for r in results) / len(results)
            print(f"  [reasoning] {i}/{len(tasks)}  accuracy so far {acc:.1%}")
    return {"summary": summarize(results), "results": [asdict(r) for r in results]}
