"""評価対象モデルの抽象化と、プローブタスクの実行(Phase 7)。

MyLLM(MLX)も比較対象(Ollama 上の Qwen など)も同じ `LanguageModel` インターフェースで扱い、
同じタスク・同じ採点で並べる。
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal, Protocol

import mlx.core as mx

from myllm.evaluation.tasks.base import Task, score_exact
from myllm.inference.generate import generate_tokens
from myllm.tokenizer.bpe import BPETokenizer
from myllm.tokenizer.special import ENDOFTEXT, IM_END
from myllm.training.losses_mlx import log_softmax


class LanguageModel(Protocol):
    name: str
    supports_logprobs: bool

    def logprob_continuation(self, prompt: str, continuation: str) -> float:
        """prompt の続きとして continuation が出る log 確率(トークンの和)。"""
        ...

    def n_continuation_tokens(self, prompt: str, continuation: str) -> int:
        """logprob_continuation が足し合わせたトークン数(長さ正規化の分母)。"""
        ...

    def generate(
        self, prompt: str, max_tokens: int = 32, temperature: float = 0.0, seed: int | None = None
    ) -> str:
        """prompt の続きを生成する。seed を渡すと同じ出力を再現できる(temperature > 0 のとき)。"""
        ...


class MyLLMRunner:
    """MLX の MyLLM を LanguageModel として包む。

    chat=True にすると `generate` がチャットテンプレートを適用する(Phase 8 以降の Chat モデル)。
    多肢選択の尤度計算(`logprob_continuation`)は素の続きのままで、base と Chat を同じ土俵で測る。
    """

    supports_logprobs = True

    def __init__(
        self, model, tokenizer: BPETokenizer, name: str = "myllm", chat: bool = False
    ) -> None:
        self.model = model
        self.tok = tokenizer
        self.name = name
        self.chat = chat
        self.eot = tokenizer.special_tokens[ENDOFTEXT]
        self.im_end = tokenizer.special_tokens[IM_END]

    def _continuation_ids(self, prompt: str, continuation: str) -> tuple[list[int], int]:
        """prompt + continuation のトークン列(max_seq_len に切り詰め)と、採点対象のトークン数。"""
        p_ids = self.tok.encode(prompt)
        c_ids = self.tok.encode(continuation)
        ids = (p_ids + c_ids)[-self.model.config.max_seq_len :]
        return ids, min(len(c_ids), len(ids) - 1)

    def n_continuation_tokens(self, prompt: str, continuation: str) -> int:
        return self._continuation_ids(prompt, continuation)[1]

    def logprob_continuation(self, prompt: str, continuation: str) -> float:
        ids, n_c = self._continuation_ids(prompt, continuation)
        logits = self.model(mx.array([ids[:-1]]))[0]  # 位置 t の logits は位置 t+1 の予測
        lp = log_softmax(logits.astype(mx.float32), axis=-1)
        targets = mx.array(ids[1:])
        picked = mx.take_along_axis(lp, targets[:, None], axis=-1)[:, 0]
        total = mx.sum(picked[-n_c:])
        mx.eval(total)
        return float(total.item())

    def generate(
        self, prompt: str, max_tokens: int = 32, temperature: float = 0.0, seed: int | None = None
    ) -> str:
        if seed is not None:
            mx.random.seed(seed)  # サンプリングは mx.random の既定キーを使う
        if self.chat:
            from myllm.posttrain.chat_template import generation_prompt_ids

            ids = generation_prompt_ids(self.tok, [{"role": "user", "content": prompt}])
            stop = {self.eot, self.im_end}
        else:
            ids = self.tok.encode(prompt)
            stop = {self.eot}
        out = list(generate_tokens(self.model, ids, max_tokens, temperature, stop_ids=stop))
        return self.tok.decode(out).strip() if self.chat else self.tok.decode(out)


@dataclass
class TaskResult:
    task_id: str
    category: str
    correct: float
    prediction: str


MCScoring = Literal["sum", "mean"]  # sum: log 確率の和(既定)、mean: トークン数で割る(長さ正規化)


def mc_score(lm: LanguageModel, prompt: str, choice: str, scoring: MCScoring) -> float:
    """1 つの選択肢の尤度スコア。mean は長い選択肢が不利にならないようトークン数で割る。"""
    lp = lm.logprob_continuation(prompt, choice)
    if scoring == "sum":
        return lp
    return lp / max(1, lm.n_continuation_tokens(prompt, choice))


def run_task(lm: LanguageModel, task: Task, mc_scoring: MCScoring = "sum") -> TaskResult:
    if task.kind == "mc":
        if getattr(lm, "supports_logprobs", True):
            # 尤度ベース:各選択肢の log 確率を比べる(小さなモデルでも安定)
            scores = [mc_score(lm, task.prompt, c, mc_scoring) for c in task.choices]
            best = task.choices[max(range(len(scores)), key=lambda i: scores[i])]
        else:
            # 生成ベース:記号を選ばせる(log 確率が取れない API 経由のモデル)
            from myllm.evaluation.judge.ollama import format_mc_prompt, parse_mc_letter

            mc_prompt = format_mc_prompt(task.prompt, task.choices)
            choose = getattr(lm, "generate_choice", None)
            out = (
                choose(mc_prompt)
                if choose
                else lm.generate(mc_prompt, max_tokens=4, temperature=0.0)
            )
            idx = parse_mc_letter(out, len(task.choices))
            best = task.choices[idx] if idx is not None else ""
        return TaskResult(task.id, task.category, 1.0 if best == task.answer else 0.0, best)
    pred = lm.generate(task.prompt, max_tokens=task.meta.get("max_tokens", 16), temperature=0.0)
    return TaskResult(task.id, task.category, score_exact(pred, task.answer), pred)


def run_tasks(lm: LanguageModel, tasks: list[Task], mc_scoring: MCScoring = "sum") -> dict:
    """カテゴリ別の正答率と、全結果を返す。"""
    results = [run_task(lm, t, mc_scoring) for t in tasks]
    by_cat: dict[str, list[float]] = defaultdict(list)
    for r in results:
        by_cat[r.category].append(r.correct)
    acc = {c: sum(v) / len(v) for c, v in by_cat.items()}
    n_choices = {t.category: len(t.choices) for t in tasks if t.kind == "mc"}
    return {
        "model": lm.name,
        "mc_scoring": mc_scoring,
        "accuracy": acc,
        "chance": {c: (1.0 / n if n else 0.0) for c, n in n_choices.items()},
        "n": {c: len(v) for c, v in by_cat.items()},
        "results": results,
    }


def chance_level(n_choices: int) -> float:
    return 1.0 / n_choices if n_choices else math.nan
