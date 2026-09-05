"""学習ループ(MLX 主実装)。

1 ステップ = grad_accum_steps 個のマイクロバッチで勾配を足し合わせ → 勾配クリッピング →
LR スケジュール → AdamW 更新。定期的に val loss を測り、checkpoint を書き、metrics.jsonl に記録する。
中断(Ctrl-C / SIGTERM)時は checkpoint を書いてから終了し、`--resume` で同じ軌道を続けられる
(データの乱数状態と optimizer 状態も保存するので、中断なしの実行と結果が一致する。tests/test_trainer.py)。
"""

from __future__ import annotations

import json
import shutil
import signal
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

from myllm.data.dataset import TokenDataset
from myllm.training.config import TrainConfig
from myllm.training.losses_mlx import cross_entropy
from myllm.training.optimizer import AdamW
from myllm.training.schedule import LRSchedule
from myllm.utils.experiment import ExperimentDir

DTYPES = {"bfloat16": mx.bfloat16, "float16": mx.float16, "float32": mx.float32}


def grad_norm(grads: dict) -> mx.array:
    """全パラメータをまとめた勾配の L2 ノルム。"""
    return mx.sqrt(sum(mx.sum(g.astype(mx.float32) ** 2) for _, g in tree_flatten(grads)))


def clip_grads(grads: dict, max_norm: float) -> tuple[dict, mx.array]:
    """ノルムが max_norm を超えていたら全体を縮める(方向は変えない)。"""
    norm = grad_norm(grads)
    scale = mx.minimum(1.0, max_norm / (norm + 1e-6))
    return tree_map(lambda g: (g * scale).astype(g.dtype), grads), norm


def default_loss_fn(model: nn.Module, x: mx.array, y: mx.array) -> mx.array:
    """事前学習・SFT の loss:次トークンの cross-entropy(y の IGNORE_INDEX は除く)。"""
    return cross_entropy(model(x), y)


def split_loss_output(out: Any) -> tuple[mx.array, dict[str, mx.array]]:
    """loss 関数の戻り値はスカラーか (スカラー, 補助指標の dict)。DPO は報酬マージンなどを補助指標で返す。"""
    if isinstance(out, tuple):
        return out[0], dict(out[1])
    return out, {}


class Trainer:
    def __init__(
        self,
        cfg: TrainConfig,
        model: nn.Module,
        train_data: TokenDataset,
        val_data: dict[str, TokenDataset],
        exp: ExperimentDir,
        loss_fn: Callable[..., Any] | None = None,
    ) -> None:
        """loss_fn(model, *batch) はバッチ(train_data.sample_batch の戻り値)を受け取る。既定は cross-entropy。"""
        self.cfg = cfg
        self.model = model
        self.train_data = train_data
        self.val_data = val_data
        self.exp = exp
        self.loss_fn = loss_fn or default_loss_fn
        self.step = 0
        self.tokens_seen = 0
        self._stop = False

        model.set_dtype(DTYPES[cfg.dtype])
        self.opt = AdamW(cfg.peak_lr, cfg.betas, cfg.eps, cfg.weight_decay)
        self.sched = LRSchedule(
            cfg.peak_lr, cfg.warmup_steps, cfg.total_steps, cfg.min_lr_ratio, cfg.schedule
        )

        if cfg.mlx_cache_limit_gb > 0:
            # 学習中も他のアプリが使えるよう、MLX が保持する空きバッファの量を抑える
            mx.set_cache_limit(int(cfg.mlx_cache_limit_gb * 1e9))

        raw = nn.value_and_grad(model, self.loss_fn)
        if cfg.compile:
            # 計算グラフをトレースして要素ごとの演算を融合する。パラメータは optimizer が毎ステップ
            # 新しい配列に置き換えるので、model.state を inputs / outputs に渡して「入力・出力」として扱わせる
            # (渡さないと最初にトレースした時点のパラメータが定数として焼き込まれ、
            #  value_and_grad が内部で差し込むトレーサがモデルに残って eval できなくなる)
            state = [model.state]

            def fwd_bwd(*batch: mx.array):
                return raw(model, *batch)

            compiled = mx.compile(fwd_bwd, inputs=state, outputs=state)
            self.loss_and_grad = lambda _m, *batch: compiled(*batch)
        else:
            self.loss_and_grad = raw

    # ------------------------------------------------------------------
    # 1 ステップ

    def train_step(self) -> dict[str, float]:
        cfg = self.cfg
        acc_grads = None
        acc_loss = mx.array(0.0)
        acc_aux: dict[str, mx.array] = {}
        for _ in range(cfg.grad_accum_steps):
            batch = self.train_data.sample_batch(cfg.batch_size)
            out, grads = self.loss_and_grad(self.model, *batch)
            loss, aux = split_loss_output(out)
            # マイクロバッチの勾配を足し合わせる(平均は最後に取る)
            acc_grads = (
                grads if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, grads)
            )
            acc_loss = acc_loss + loss
            for k, v in aux.items():
                acc_aux[k] = acc_aux.get(k, mx.array(0.0)) + v
            # 中間結果を確定させ、計算グラフが溜まりすぎないようにする
            mx.eval(acc_grads, acc_loss, *acc_aux.values())
        assert acc_grads is not None
        grads = tree_map(lambda g: g / cfg.grad_accum_steps, acc_grads)
        grads, norm = clip_grads(grads, cfg.grad_clip)
        lr = self.sched(self.step)
        self.opt.learning_rate = lr
        self.opt.update(self.model, grads)
        mx.eval(self.model.parameters(), self.opt.state, norm)
        self.step += 1
        self.tokens_seen += cfg.tokens_per_step
        metrics = {
            "loss": (acc_loss / cfg.grad_accum_steps).item(),
            "lr": lr,
            "grad_norm": norm.item(),
        }
        metrics |= {k: (v / cfg.grad_accum_steps).item() for k, v in acc_aux.items()}
        return metrics

    # ------------------------------------------------------------------
    # 評価

    def evaluate(self) -> dict[str, float]:
        """val ソースごとに固定の窓で平均 loss を測る(毎回同じ窓なので比較できる)。"""
        out: dict[str, float] = {}
        for name, ds in self.val_data.items():
            saved = ds.state()
            ds.load_state({"rng": _seeded_state(1234)})
            total = 0.0
            aux_total: dict[str, float] = {}
            for _ in range(self.cfg.eval_batches):
                batch = ds.sample_batch(self.cfg.batch_size)
                loss, aux = split_loss_output(self.loss_fn(self.model, *batch))
                total += loss.item()
                for k, v in aux.items():
                    aux_total[k] = aux_total.get(k, 0.0) + v.item()
            ds.load_state(saved)
            out[f"val_loss/{name}"] = total / self.cfg.eval_batches
            for k, v in aux_total.items():
                out[f"val_{k}/{name}"] = v / self.cfg.eval_batches
        if out:
            losses = [v for k, v in out.items() if k.startswith("val_loss/")]
            out["val_loss"] = sum(losses) / len(losses)
        return out

    # ------------------------------------------------------------------
    # checkpoint

    def save_checkpoint(self, tag: str | None = None) -> Path:
        ckpt_dir = self.exp.checkpoints_dir / (tag or f"step_{self.step:07d}")
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(
            str(ckpt_dir / "model.safetensors"), dict(tree_flatten(self.model.parameters()))
        )
        opt_sd = self.opt.state_dict()
        if opt_sd["state"]:
            mx.save_safetensors(str(ckpt_dir / "optimizer.safetensors"), opt_sd["state"])
        state: dict[str, Any] = {
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "optimizer": {"step": opt_sd["step"], "learning_rate": opt_sd["learning_rate"]},
            "train_data": self.train_data.state(),
            "config": self.cfg.to_dict(),
        }
        (ckpt_dir / "trainer_state.json").write_text(
            json.dumps(state, default=str), encoding="utf-8"
        )
        (self.exp.checkpoints_dir / "latest").write_text(ckpt_dir.name, encoding="utf-8")
        self._prune_checkpoints()
        return ckpt_dir

    def _prune_checkpoints(self) -> None:
        steps = sorted(p for p in self.exp.checkpoints_dir.glob("step_*") if p.is_dir())
        for old in steps[: -self.cfg.keep_last_checkpoints]:
            shutil.rmtree(old)

    def load_checkpoint(self, ckpt_dir: Path) -> None:
        weights = mx.load(str(ckpt_dir / "model.safetensors"))
        self.model.load_weights(list(weights.items()), strict=True)
        state = json.loads((ckpt_dir / "trainer_state.json").read_text(encoding="utf-8"))
        opt_state = (
            mx.load(str(ckpt_dir / "optimizer.safetensors"))
            if (ckpt_dir / "optimizer.safetensors").exists()
            else {}
        )
        self.opt.load_state_dict({**state["optimizer"], "state": opt_state})
        self.step = state["step"]
        self.tokens_seen = state["tokens_seen"]
        self.train_data.load_state(_json_to_rng_state(state["train_data"]))
        mx.eval(self.model.parameters(), self.opt.state)

    @staticmethod
    def latest_checkpoint(exp: ExperimentDir) -> Path | None:
        pointer = exp.checkpoints_dir / "latest"
        if not pointer.exists():
            return None
        return exp.checkpoints_dir / pointer.read_text(encoding="utf-8").strip()

    # ------------------------------------------------------------------
    # ループ

    def train(self, max_steps: int | None = None) -> None:
        cfg = self.cfg
        target = min(cfg.total_steps, self.step + max_steps) if max_steps else cfg.total_steps
        self._install_signal_handlers()
        print(
            f"train: step {self.step} → {target}  ({cfg.tokens_per_step:,} tokens/step, {cfg.dtype})"
        )
        t_last, tokens_last = time.perf_counter(), self.tokens_seen
        t_ckpt = time.perf_counter()
        while self.step < target and not self._stop:
            metrics = self.train_step()
            if self.step % cfg.log_every == 0 or self.step == target:
                now = time.perf_counter()
                tok_s = (self.tokens_seen - tokens_last) / max(now - t_last, 1e-9)
                t_last, tokens_last = now, self.tokens_seen
                metrics |= {"tokens_seen": self.tokens_seen, "tokens_per_sec": tok_s}
                self.exp.log_metrics(self.step, **metrics)
                print(
                    f"  step {self.step:6d}/{cfg.total_steps}  loss {metrics['loss']:.4f}  lr {metrics['lr']:.2e}  gnorm {metrics['grad_norm']:.2f}  {tok_s:,.0f} tok/s"
                )
            if cfg.eval_every and self.step % cfg.eval_every == 0:
                ev = self.evaluate()
                self.exp.log_metrics(self.step, **ev)
                print("  eval:", "  ".join(f"{k} {v:.4f}" for k, v in ev.items()))
            due_by_step = cfg.checkpoint_every and self.step % cfg.checkpoint_every == 0
            due_by_time = (
                cfg.checkpoint_every_minutes > 0
                and (time.perf_counter() - t_ckpt) >= cfg.checkpoint_every_minutes * 60
            )
            if due_by_step or due_by_time:
                self.save_checkpoint()
                t_ckpt = time.perf_counter()
        if self._stop:
            print(f"中断: step {self.step} で checkpoint を保存して終了")
            self.save_checkpoint()
        elif self.step >= cfg.total_steps:
            ev = self.evaluate()
            self.exp.log_metrics(self.step, **ev)
            self.save_checkpoint("final")
            print("final eval:", "  ".join(f"{k} {v:.4f}" for k, v in ev.items()))

    def _install_signal_handlers(self) -> None:
        def handler(signum, _frame) -> None:
            print(f"\nsignal {signum} を受信。現在のステップの終了後に停止します")
            self._stop = True

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, handler)
            except ValueError:
                pass  # メインスレッド以外(テスト)では設定できない


def _seeded_state(seed: int) -> dict:
    import numpy as np

    return np.random.default_rng(seed).bit_generator.state


def _json_to_rng_state(state: dict) -> dict:
    """json.dumps(default=str) で文字列化された numpy 乱数状態の整数を戻す(他のキーはそのまま)。"""
    rng = state["rng"]
    if isinstance(rng, dict) and "state" in rng and isinstance(rng["state"].get("state"), str):
        rng["state"]["state"] = int(rng["state"]["state"])
        rng["state"]["inc"] = int(rng["state"]["inc"])
    return state
