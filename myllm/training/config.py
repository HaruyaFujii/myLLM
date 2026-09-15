"""学習設定(YAML で管理。configs/train/*.yaml)。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class DataSourceConfig:
    name: str
    path: str  # .bin(uint16 memmap)
    weight: float = 1.0


@dataclass
class TrainConfig:
    run_name: str = "v0_1"
    model_config: str = "configs/model/tiny.yaml"
    train_sources: list[DataSourceConfig] = field(default_factory=list)
    val_sources: list[DataSourceConfig] = field(default_factory=list)

    seq_len: int = 512
    batch_size: int = 32  # 1 マイクロバッチの系列数
    grad_accum_steps: int = 1  # 実効バッチ = batch_size × grad_accum_steps
    total_tokens: int = 100_000_000  # 学習トークン総数。total_steps はこれから決まる

    peak_lr: float = 1e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 200
    schedule: str = "cosine"
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    grad_clip: float = 1.0
    dtype: str = "bfloat16"  # モデル重みの dtype。optimizer は float32 のマスターを持つ
    fast_attention: bool = (
        False  # mx.fast.scaled_dot_product_attention を使う(自作版と一致確認済みの場合のみ)
    )

    log_every: int = 10
    eval_every: int = 250
    eval_batches: int = 20
    checkpoint_every: int = 500
    checkpoint_every_minutes: float = (
        0.0  # 0 なら無効。長時間学習では 30 分ごとなどに時間ベースでも保存する
    )
    keep_last_checkpoints: int = 2
    sampling: str = "random"  # "random"(復元抽出、Phase 5)| "epoch"(重複なく 1 周ずつ、Phase 6)
    data_format: str = "tokens"  # "tokens"(.bin の事前学習)| "chat"(会話 JSONL の SFT、Phase 8)| "preference"(選好 JSONL の DPO、Phase 9)
    moe_aux_coef: float = 0.01  # MoE の負荷分散損失の係数(Switch Transformer の既定)
    tokenizer_path: str = "data/tokenizer/myllm-32k.json"  # chat / grpo のデータと Phase 11 の Tokenizer アブレーションで使う
    init_from: str | None = (
        None  # 学習済み checkpoint のディレクトリ。重みだけ読み込む(SFT / DPO の初期値。DPO では参照方策にもなる)
    )
    dpo_beta: float = 0.1  # DPO の β(Phase 9)。参照方策からどれだけ離れてよいかの温度
    dpo_label_smoothing: float = 0.0  # 保守的 DPO:選好ラベルが逆である確率(0 なら素の DPO)
    fast_kernels: bool = False  # mx.fast.rms_norm / rope(MLX)
    # GRPO(Phase 10、data_format == "grpo")。myllm/posttrain/grpo.py
    grpo_group_size: int = 8  # G:同じ問題から取るサンプル数
    grpo_max_new_tokens: int = 256  # 1 応答の生成上限
    grpo_temperature: float = 1.0  # 生成の temperature(方策そのものから引くなら 1.0)
    grpo_top_p: float = 1.0  # 1.0 で無効
    grpo_clip_eps: float = 0.2  # 方策比の clip 幅 ε
    grpo_kl_coef: float = 0.02  # 参照方策からの KL ペナルティ係数 β
    grpo_format_weight: float = 0.5  # 報酬 = 正誤 + この重み × 形式
    grpo_reward_mode: str = (
        "correct+format"  # correct+format | correct_only | format_only | short(配管確認)
    )
    grpo_length_target: int = 32  # reward_mode == "short" のときの応答長の上限
    compile: bool = False  # forward + backward を mx.compile で融合(約 +10%)
    mlx_cache_limit_gb: float = (
        0.0  # MLX のバッファキャッシュ上限。0 なら既定。学習中に他のアプリへメモリを残す
    )
    seed: int = 0

    @property
    def tokens_per_step(self) -> int:
        return self.batch_size * self.grad_accum_steps * self.seq_len

    @property
    def total_steps(self) -> int:
        return max(1, self.total_tokens // self.tokens_per_step)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["betas"] = list(self.betas)
        return d

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> TrainConfig:
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        d["train_sources"] = [DataSourceConfig(**s) for s in d.get("train_sources", [])]
        d["val_sources"] = [DataSourceConfig(**s) for s in d.get("val_sources", [])]
        if "betas" in d:
            d["betas"] = tuple(float(b) for b in d["betas"])
        # YAML は "3e-4" を文字列として読む(1.1 仕様では "3.0e-4" が float)。数値項目は明示的に変換する
        for key in (
            "peak_lr",
            "min_lr_ratio",
            "weight_decay",
            "eps",
            "grad_clip",
            "checkpoint_every_minutes",
            "mlx_cache_limit_gb",
            "dpo_beta",
            "dpo_label_smoothing",
            "grpo_temperature",
            "grpo_top_p",
            "grpo_clip_eps",
            "grpo_kl_coef",
            "grpo_format_weight",
            "moe_aux_coef",
        ):
            if key in d:
                d[key] = float(d[key])
        for key in (
            "seq_len",
            "batch_size",
            "grad_accum_steps",
            "total_tokens",
            "warmup_steps",
            "log_every",
            "eval_every",
            "eval_batches",
            "checkpoint_every",
            "keep_last_checkpoints",
            "seed",
            "grpo_group_size",
            "grpo_max_new_tokens",
            "grpo_length_target",
        ):
            if key in d:
                d[key] = int(d[key])
        return cls(**d)
