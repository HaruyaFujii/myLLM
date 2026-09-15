"""GRPO(Group Relative Policy Optimization、Shao et al. 2024「DeepSeekMath」§4)の自作(Phase 10)。

PPO から価値関数(critic)を取り除いた方策勾配法。1 つの問題 x から G 本の応答 {y_1..y_G} を
サンプルし、報酬 r_i の**グループ内の相対値**をアドバンテージにする:

    A_i = (r_i − mean(r)) / std(r)

目的関数(1 トークンあたり、最大化):
    min( ρ_t A_i,  clip(ρ_t, 1−ε, 1+ε) A_i ) − β · KL_t
    ρ_t = π_θ(y_t | x, y_<t) / π_old(y_t | x, y_<t)          (方策比。生成時の方策 π_old との比)
    KL_t = π_ref/π_θ − log(π_ref/π_θ) − 1                     (k3 推定量。常に ≥ 0、不偏)

実装対応:
  - 生成(π_old = 生成時の π_θ)と学習を分ける。`GRPODataset.sample_batch` が生成・報酬・アドバンテージ・
    π_old と π_ref の log 確率まで作り、`make_grpo_loss_fn` の loss が上の式を計算する。
    Trainer 本体は SFT / DPO と同じ(`loss_fn(model, *batch)`)。
  - 生成した方策で 1 回だけ更新する(μ = 1)ので ρ_t = 1 で clip は効かない。**式は一般形で書き、
    テストで clip の挙動を確認する**(μ > 1 に拡張したときそのまま使える)。
  - KL は Dr. GRPO / DAPO と同じくトークン単位で平均する(系列長で正規化しない)。長い応答の
    1 トークンの重みが軽くならないので「長さを伸ばして罰を薄める」抜け道を作らない。
  - MLX では勾配は `nn.value_and_grad` の関数変換で取る。生成(`generate_batch`)と π_old / π_ref の
    forward は変換の外で行い、値だけ(`mx.eval` 済みの配列)を loss に渡す。

理論の詳細と実測は notes/phase10_reasoning.md。
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import mlx.core as mx
import numpy as np

from myllm.inference.generate import generate_batch
from myllm.posttrain.chat_template import generation_prompt_ids
from myllm.posttrain.rewards import group_advantages, reward_by_mode
from myllm.posttrain.sft_dataset import pack_examples
from myllm.posttrain.tasks.base import ReasoningTask
from myllm.tokenizer.bpe import BPETokenizer
from myllm.tokenizer.special import ENDOFTEXT, IM_END, PAD
from myllm.training.losses_mlx import IGNORE_INDEX

SAMPLE_LOG_EVERY = 20  # sample_batch 何回ごとに 1 グループの生成例を rollouts.jsonl に残すか


def token_log_probs(logits: mx.array, targets: mx.array) -> tuple[mx.array, mx.array]:
    """logits (B, T, V)、targets (B, T) → (log π(y_t) (B, T), mask (B, T))。ignore_index の位置は 0。

    `sequence_log_prob` と同じ logsumexp 形式(語彙全体の log 確率は実体化しない)。
    GRPO はトークンごとの比 ρ_t が要るので系列で足さずに返す。
    """
    n_batch, n_pos, vocab = logits.shape
    flat = logits.reshape(-1, vocab).astype(mx.float32)
    t = targets.reshape(-1)
    safe = mx.where(t == IGNORE_INDEX, 0, t)
    lse = mx.logsumexp(flat, axis=-1)
    picked = mx.take_along_axis(flat, safe[:, None], axis=-1)[:, 0]
    mask = (t != IGNORE_INDEX).astype(mx.float32)
    return ((picked - lse) * mask).reshape(n_batch, n_pos), mask.reshape(n_batch, n_pos)


def grpo_loss(
    logp: mx.array,
    old_logp: mx.array,
    ref_logp: mx.array,
    advantages: mx.array,
    mask: mx.array,
    clip_eps: float,
    kl_coef: float,
) -> tuple[mx.array, dict[str, mx.array]]:
    """(B, T) のトークン log 確率 3 種と (B,) のアドバンテージから、最小化する loss と補助指標を返す。"""
    adv = advantages[:, None]
    ratio = mx.exp(logp - old_logp)
    surrogate = mx.minimum(ratio * adv, mx.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv)
    log_ref_over_pi = ref_logp - logp
    kl = mx.exp(log_ref_over_pi) - log_ref_over_pi - 1.0
    per_token = -surrogate + kl_coef * kl
    n_tokens = mx.maximum(mx.sum(mask), 1.0)
    loss = mx.sum(per_token * mask) / n_tokens
    clipped = (mx.abs(ratio - 1.0) > clip_eps).astype(mx.float32)
    aux = {
        "kl": mx.sum(kl * mask) / n_tokens,
        "clip_frac": mx.sum(clipped * mask) / n_tokens,
        "policy_loss": -mx.sum(surrogate * mask) / n_tokens,
    }
    return loss, aux


def make_grpo_loss_fn(clip_eps: float, kl_coef: float) -> Callable[..., object]:
    """Trainer 用。バッチは (x, y, old_logp, ref_logp, advantages, stats)。

    stats は生成側で測った (平均報酬, 正答率, 形式スコア, 平均応答長) で、loss には使わず
    補助指標として metrics.jsonl に流すためだけに通す。
    """

    def loss_fn(
        model,
        x: mx.array,
        y: mx.array,
        old_logp: mx.array,
        ref_logp: mx.array,
        advantages: mx.array,
        stats: mx.array,
    ):
        logp, mask = token_log_probs(model(x), y)
        loss, aux = grpo_loss(logp, old_logp, ref_logp, advantages, mask, clip_eps, kl_coef)
        aux |= {
            "reward": stats[0],
            "correct": stats[1],
            "format": stats[2],
            "response_len": stats[3],
        }
        return loss, aux

    return loss_fn


class GRPODataset:
    """問題集 → (x, y, old_logp, ref_logp, advantages, stats) のバッチを**その場で生成**する。

    sample_batch(n) は n 問を引き、各問題から G 本を `generate_batch` でサンプルし、報酬とアドバンテージを
    付け、学習系列(プロンプト + 応答 + <|im_end|>、応答部分だけ loss)に詰める。
    π_old(= 生成した今の方策)と π_ref(参照方策)のトークン log 確率もここで forward して添える。
    `attach(model, ref_model)` で方策と参照方策を渡してから使う。
    """

    def __init__(
        self,
        tasks: list[ReasoningTask],
        tokenizer: BPETokenizer,
        seq_len: int,
        group_size: int,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_p: float | None = None,
        format_weight: float = 0.5,
        seed: int = 0,
        sample_log: Path | None = None,
        reward_mode: str = "correct+format",
        length_target: int = 32,
    ) -> None:
        if not tasks:
            raise ValueError("問題がない")
        if group_size < 2:
            raise ValueError("group_size は 2 以上(1 だとアドバンテージが常に 0)")
        self.tasks = tasks
        self.tok = tokenizer
        self.seq_len = seq_len
        self.group_size = group_size
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = None if top_p is None or top_p >= 1.0 else top_p
        self.format_weight = format_weight
        self.reward_mode = reward_mode
        self.length_target = length_target
        self.rng = np.random.default_rng(seed)
        self.sample_log = sample_log
        self.pad_id = tokenizer.special_tokens[PAD]
        self.im_end = tokenizer.special_tokens[IM_END]
        self.stop_ids = {self.im_end, tokenizer.special_tokens[ENDOFTEXT]}
        self.model = None
        self.ref_model = None
        self.n_calls = 0

    def attach(self, model, ref_model) -> None:
        self.model = model
        self.ref_model = ref_model

    def __len__(self) -> int:
        return len(self.tasks)

    def describe(self) -> str:
        return f"{len(self.tasks)} tasks, G={self.group_size}, max_new_tokens={self.max_new_tokens}"

    # ------------------------------------------------------------------
    # 生成

    def rollout(self, task: ReasoningTask) -> list[dict]:
        """1 問から G 本を生成し、各本の {ids, mask, text, reward, correct, format, n_tokens} を返す。"""
        if self.model is None:
            raise RuntimeError("attach(model, ref_model) を先に呼ぶ")
        prompt_ids = generation_prompt_ids(self.tok, [{"role": "user", "content": task.prompt}])
        outputs = generate_batch(
            self.model,
            prompt_ids,
            self.group_size,
            self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            stop_ids=self.stop_ids,
        )
        rows = []
        for out in outputs:
            text = self.tok.decode(out)
            reward, correct, fmt = reward_by_mode(
                self.reward_mode,
                text,
                task.answer,
                len(out),
                self.format_weight,
                self.length_target,
            )
            # 停止トークンで終わった(= 上限に達していない)応答には <|im_end|> を付けて「止まり方」も学ばせる
            stopped = len(out) < self.max_new_tokens
            response = out + ([self.im_end] if stopped else [])
            ids = (prompt_ids + response)[: self.seq_len + 1]
            mask = ([0] * len(prompt_ids) + [1] * len(response))[: self.seq_len + 1]
            rows.append(
                {
                    "ids": np.asarray(ids, dtype=np.int32),
                    "mask": np.asarray(mask, dtype=np.int8),
                    "text": text,
                    "reward": reward,
                    "correct": correct,
                    "format": fmt,
                    "n_tokens": len(out),
                }
            )
        return rows

    def _log_samples(self, task: ReasoningTask, rows: list[dict]) -> None:
        if self.sample_log is None:
            return
        self.sample_log.parent.mkdir(parents=True, exist_ok=True)
        with self.sample_log.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "call": self.n_calls,
                        "task": task.id,
                        "prompt": task.prompt,
                        "answer": task.answer,
                        "samples": [
                            {k: r[k] for k in ("text", "reward", "correct", "format", "n_tokens")}
                            for r in rows
                        ],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    def _token_logp(self, model, x: np.ndarray, y: np.ndarray) -> mx.array:
        logp, _ = token_log_probs(model(mx.array(x)), mx.array(y))
        mx.eval(logp)
        return logp

    def sample_batch(self, batch_size: int) -> tuple[mx.array, ...]:
        # 生成の乱数も numpy 側の rng から種を引く(checkpoint からの再開と val の固定窓で再現できる)
        mx.random.seed(int(self.rng.integers(0, 2**31 - 1)))
        idx = self.rng.integers(0, len(self.tasks), size=batch_size)
        groups = [(self.tasks[i], self.rollout(self.tasks[i])) for i in idx]
        self.n_calls += 1
        if self.n_calls % SAMPLE_LOG_EVERY == 1:
            self._log_samples(*groups[0])

        rewards = np.array([[r["reward"] for r in rows] for _, rows in groups], dtype=np.float32)
        adv = group_advantages(rewards).reshape(-1)
        examples = [(r["ids"], r["mask"]) for _, rows in groups for r in rows]
        width = min(self.seq_len + 1, max(len(ids) for ids, _ in examples))
        x, y = pack_examples(examples, width, self.pad_id)
        old_logp = self._token_logp(self.model, x, y)
        ref_logp = self._token_logp(self.ref_model, x, y)
        flat = [r for _, rows in groups for r in rows]
        stats = mx.array(
            [
                float(np.mean([r["reward"] for r in flat])),
                float(np.mean([r["correct"] for r in flat])),
                float(np.mean([r["format"] for r in flat])),
                float(np.mean([r["n_tokens"] for r in flat])),
            ],
            dtype=mx.float32,
        )
        return mx.array(x), mx.array(y), old_logp, ref_logp, mx.array(adv), stats

    # ------------------------------------------------------------------
    # checkpoint / resume 用

    def state(self) -> dict:
        return {"rng": self.rng.bit_generator.state, "n_calls": self.n_calls}

    def load_state(self, state: dict) -> None:
        self.rng.bit_generator.state = state["rng"]
        self.n_calls = int(state.get("n_calls", 0))
