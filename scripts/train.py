"""汎用の学習エントリ(Phase 5 以降)。

uv run python scripts/train.py --config configs/train/v0_1.yaml
uv run python scripts/train.py --config configs/train/v0_1.yaml --resume experiments/20260904_v0_1
uv run python scripts/train.py --config ... --max-steps 20      # 動作確認用に途中で止める
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.paths import PROJECT_ROOT, configure_caches  # noqa: E402

configure_caches()

from mlx.utils import tree_flatten  # noqa: E402

from myllm.data.dataset import EpochTokenDataset, Source, TokenDataset  # noqa: E402
from myllm.model.config import ModelConfig  # noqa: E402
from myllm.model.mlx_impl.model import MyLLM  # noqa: E402
from myllm.posttrain.dpo import PreferenceDataset, make_dpo_loss_fn  # noqa: E402
from myllm.posttrain.sft_dataset import SFTDataset  # noqa: E402
from myllm.tokenizer.bpe import BPETokenizer  # noqa: E402
from myllm.training.config import TrainConfig  # noqa: E402
from myllm.training.loop import DTYPES, Trainer  # noqa: E402
from myllm.utils.experiment import ExperimentDir  # noqa: E402
from myllm.utils.seed import set_seed  # noqa: E402


def build(cfg: TrainConfig, exp: ExperimentDir) -> Trainer:
    model_cfg = ModelConfig.load(PROJECT_ROOT / cfg.model_config)
    model_cfg.fast_attention = cfg.fast_attention
    model_cfg.fast_kernels = cfg.fast_kernels
    if model_cfg.max_seq_len < cfg.seq_len:
        raise ValueError(f"model max_seq_len {model_cfg.max_seq_len} < seq_len {cfg.seq_len}")
    set_seed(cfg.seed)
    model = MyLLM(model_cfg)
    loss_fn = None
    if cfg.data_format in ("chat", "preference", "grpo"):
        tok = BPETokenizer.load(PROJECT_ROOT / cfg.tokenizer_path)
    if cfg.data_format == "chat":
        # SFT:会話 JSONL → テンプレート化 + loss マスク。Trainer 本体は事前学習と同じ
        train_data = SFTDataset.from_jsonl(
            [PROJECT_ROOT / s.path for s in cfg.train_sources], tok, cfg.seq_len, cfg.seed
        )
        val_data = {
            s.name: SFTDataset.from_jsonl(
                [PROJECT_ROOT / s.path], tok, cfg.seq_len, cfg.seed + 1, limit=2000
            )
            for s in cfg.val_sources
        }
    elif cfg.data_format == "preference":
        # DPO:(prompt, chosen, rejected) の JSONL。loss は DPO、参照方策の log 確率は下で事前計算
        train_data = PreferenceDataset.from_jsonl(
            [PROJECT_ROOT / s.path for s in cfg.train_sources], tok, cfg.seq_len, cfg.seed
        )
        val_data = {
            s.name: PreferenceDataset.from_jsonl(
                [PROJECT_ROOT / s.path], tok, cfg.seq_len, cfg.seed + 1, limit=500
            )
            for s in cfg.val_sources
        }
        loss_fn = make_dpo_loss_fn(cfg.dpo_beta, cfg.dpo_label_smoothing)
    elif cfg.data_format == "grpo":
        # GRPO:問題集からその場で生成 → 報酬 → アドバンテージ。方策と参照方策は init_from の後で attach する
        from myllm.posttrain.grpo import GRPODataset, make_grpo_loss_fn
        from myllm.posttrain.sft_dataset import iter_jsonl
        from myllm.posttrain.tasks.base import ReasoningTask

        def grpo_dataset(paths: list[Path], seed: int, sample_log: Path | None) -> GRPODataset:
            tasks = [ReasoningTask.from_dict(r) for r in iter_jsonl(paths)]
            return GRPODataset(
                tasks,
                tok,
                cfg.seq_len,
                group_size=cfg.grpo_group_size,
                max_new_tokens=cfg.grpo_max_new_tokens,
                temperature=cfg.grpo_temperature,
                top_p=cfg.grpo_top_p,
                format_weight=cfg.grpo_format_weight,
                seed=seed,
                sample_log=sample_log,
                reward_mode=cfg.grpo_reward_mode,
                length_target=cfg.grpo_length_target,
            )

        train_data = grpo_dataset(
            [PROJECT_ROOT / s.path for s in cfg.train_sources],
            cfg.seed,
            exp.path / "rollouts.jsonl",
        )
        val_data = {
            s.name: grpo_dataset([PROJECT_ROOT / s.path], cfg.seed + 1, None)
            for s in cfg.val_sources
        }
        loss_fn = make_grpo_loss_fn(cfg.grpo_clip_eps, cfg.grpo_kl_coef)
    else:
        if model_cfg.moe_experts > 0:
            # MoE:cross-entropy に負荷分散損失を足す(Phase 11)
            from myllm.training.losses_mlx import make_moe_loss_fn

            loss_fn = make_moe_loss_fn(cfg.moe_aux_coef)
        sources = [Source(s.name, PROJECT_ROOT / s.path, s.weight) for s in cfg.train_sources]
        dataset_cls = EpochTokenDataset if cfg.sampling == "epoch" else TokenDataset
        train_data = dataset_cls(sources, cfg.seq_len, cfg.seed)
        val_data = {
            s.name: TokenDataset(
                [Source(s.name, PROJECT_ROOT / s.path, 1.0)], cfg.seq_len, cfg.seed + 1
            )
            for s in cfg.val_sources
        }
    if cfg.init_from:
        # 学習済みの重みだけを読み込む(optimizer・step は新規)。SFT / DPO の初期値
        import mlx.core as mx

        weights = mx.load(str(PROJECT_ROOT / cfg.init_from / "model.safetensors"))
        model.load_weights(list(weights.items()), strict=True)
        mx.eval(model.parameters())
        print(f"init from {cfg.init_from}")
    if cfg.data_format == "grpo":
        # 参照方策 π_ref は学習開始時の重みの**別インスタンス**(凍結)。DPO と違い log π_ref は
        # 生成した系列ごとに変わるので事前計算できず、モデルをもう 1 つ持って毎回 forward する
        import mlx.core as mx

        ref_model = MyLLM(model_cfg)
        ref_model.load_weights(list(tree_flatten(model.parameters())), strict=True)
        ref_model.set_dtype(DTYPES[cfg.dtype])
        ref_model.freeze()
        mx.eval(ref_model.parameters())
        for ds in (train_data, *val_data.values()):
            ds.attach(model, ref_model)
    if cfg.data_format == "preference":
        # 参照方策 π_ref = 学習開始時の方策。更新前の重み(= init_from)で log π_ref を計算して
        # 実験ディレクトリにキャッシュする(学習中は不変。--resume でも再計算しない)
        model.set_dtype(DTYPES[cfg.dtype])
        for name, ds in [("train", train_data), *val_data.items()]:
            ds.ensure_reference(model, 2 * cfg.batch_size, exp.path / f"ref_logp_{name}.npz")
            print(f"reference log-prob ({name}): {ds.describe()}")
    print(
        f"model: {model_cfg.name} {model_cfg.n_params_str()} params  ({model_cfg.n_params(include_embeddings=False) / 1e6:.1f}M non-embedding)"
    )
    print(f"train data: {train_data.describe()}")
    print(
        f"steps: {cfg.total_steps:,} × {cfg.tokens_per_step:,} tokens = {cfg.total_tokens / 1e6:.0f}M tokens"
    )
    return Trainer(cfg, model, train_data, val_data, exp, loss_fn=loss_fn)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None, help="再開する実験ディレクトリ")
    parser.add_argument(
        "--max-steps", type=int, default=None, help="このステップ数だけ進めて止める"
    )
    parser.add_argument("--name", default=None, help="実験名(既定は run_name)")
    args = parser.parse_args()

    cfg = TrainConfig.load(args.config)
    if args.resume:
        exp = ExperimentDir.open(args.resume)
        trainer = build(cfg, exp)
        ckpt = Trainer.latest_checkpoint(exp)
        if ckpt is None:
            raise FileNotFoundError(f"{exp.path} に checkpoint がない")
        trainer.load_checkpoint(ckpt)
        print(f"resumed from {ckpt} (step {trainer.step}, {trainer.tokens_seen:,} tokens)")
    else:
        exp = ExperimentDir.create(args.name or cfg.run_name)
        exp.save_config(
            {
                "train": cfg.to_dict(),
                "model": ModelConfig.load(PROJECT_ROOT / cfg.model_config).to_dict(),
            }
        )
        trainer = build(cfg, exp)
    print(f"experiment: {exp.path}")
    trainer.train(max_steps=args.max_steps)


if __name__ == "__main__":
    main()
