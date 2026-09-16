"""Phase 11:アブレーションとスケーリングの run を順に回す(再開可能なキュー)。

uv run python scripts/phase11_ablation.py --group architecture            # 本番(1 run 約 1 時間)
uv run python scripts/phase11_ablation.py --group architecture --dry-run  # 設定を書き出すだけ
uv run python scripts/phase11_ablation.py --group architecture --only gelu --max-steps 20   # 煙テスト
uv run python scripts/phase11_ablation.py --list

設計(plan_11 からの縮小、notes/phase11_recipe.md §1):
  - 1 要因ずつ変える。基準(abl 22M、100M トークン)は seed 2 本で回して **seed 間のばらつき** を測り、
    各変種は seed 1 本。変種の差がばらつきの 2 倍を超えるかで判断する(`ablation_report.py`)。
  - 各 run は `scripts/train.py` をサブプロセスで実行する(メモリを確実に返す)。
    `experiments/*_ablation_<group>_<variant>_s<seed>/checkpoints/final` があれば済みとして飛ばす。
"""

from __future__ import annotations

import argparse
import copy
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from myllm.utils.paths import PROJECT_ROOT, configure_caches  # noqa: E402

configure_caches()

MODELS_DIR = PROJECT_ROOT / "configs" / "model"
ABL_DIR = PROJECT_ROOT / "configs" / "ablation"
EXP_DIR = PROJECT_ROOT / "experiments"
LOG_DIR = PROJECT_ROOT / ".tmp" / "ablation"

TOKENS_DEFAULT = 100_000_000  # 1 run の学習トークン数(abl 22M で約 1 時間)
V10 = "data/processed/v1_0"
TOK_DIR = "data/processed/ablation_tok"  # scripts/phase11_tokenizer_data.py の出力

# アブレーション共通の学習設定(v0.1 tiny の設定を土台に、seq 512 / 32K tokens/step)
BASE_TRAIN: dict = {
    "model_config": "configs/model/abl.yaml",
    "train_sources": [
        {"name": "en_fineweb_edu", "path": f"{V10}/en_fineweb_edu_train.bin", "weight": 0.8},
        {"name": "ja_wikipedia", "path": f"{V10}/ja_wikipedia_train.bin", "weight": 0.2},
    ],
    "val_sources": [
        {"name": "en_fineweb_edu", "path": f"{V10}/en_fineweb_edu_val.bin"},
        {"name": "ja_wikipedia", "path": f"{V10}/ja_wikipedia_val.bin"},
    ],
    "seq_len": 512,
    "batch_size": 16,
    "grad_accum_steps": 4,
    "total_tokens": TOKENS_DEFAULT,
    "peak_lr": 1.0e-3,
    "min_lr_ratio": 0.1,
    "warmup_steps": 200,
    "schedule": "cosine",
    "weight_decay": 0.1,
    "betas": [0.9, 0.95],
    "eps": 1.0e-8,
    "grad_clip": 1.0,
    "dtype": "bfloat16",
    "fast_attention": True,
    "fast_kernels": True,
    "compile": True,
    "mlx_cache_limit_gb": 4,
    "sampling": "epoch",
    "log_every": 20,
    "eval_every": 250,
    "eval_batches": 20,
    "checkpoint_every": 1000,
    "checkpoint_every_minutes": 30,
    "keep_last_checkpoints": 1,
    "seed": 0,
}


@dataclass
class Variant:
    name: str
    model: dict = field(default_factory=dict)  # ModelConfig の上書き
    train: dict = field(default_factory=dict)  # TrainConfig の上書き
    seeds: tuple[int, ...] = (0,)
    base_model: str = "abl"  # configs/model/<name>.yaml
    note: str = ""


def mix(ja: float) -> dict:
    return {
        "train_sources": [
            {
                "name": "en_fineweb_edu",
                "path": f"{V10}/en_fineweb_edu_train.bin",
                "weight": round(1 - ja, 2),
            },
            {"name": "ja_wikipedia", "path": f"{V10}/ja_wikipedia_train.bin", "weight": ja},
        ]
    }


def tokenizer_variant(name: str, vocab: int, note: str) -> Variant:
    """語彙が違う Tokenizer で作り直したデータを使う。データは phase11_tokenizer_data.py が作る。"""
    d = f"{TOK_DIR}/{name}"
    tok = "data/tokenizer/myllm-32k.json" if name == "v32k" else f"data/tokenizer/abl_{name}.json"
    return Variant(
        name,
        model={"vocab_size": vocab + 40},  # 特殊トークン 40(myllm/tokenizer/special.py)
        train={
            "tokenizer_path": tok,
            "train_sources": [
                {"name": "en_fineweb_edu", "path": f"{d}/en_fineweb_edu_train.bin", "weight": 0.8},
                {"name": "ja_wikipedia", "path": f"{d}/ja_wikipedia_train.bin", "weight": 0.2},
            ],
            "val_sources": [
                {"name": "en_fineweb_edu", "path": f"{d}/en_fineweb_edu_val.bin"},
                {"name": "ja_wikipedia", "path": f"{d}/ja_wikipedia_val.bin"},
            ],
        },
        note=note,
    )


GROUPS: dict[str, list[Variant]] = {
    "architecture": [
        Variant("baseline", seeds=(0, 1), note="RoPE / RMSNorm / SwiGLU / GQA(kv 3) / tied"),
        Variant(
            "learned_pos", model={"pos_encoding": "learned"}, note="学習位置埋め込み(GPT-2 型)"
        ),
        Variant("layernorm", model={"norm_type": "layernorm"}, note="LayerNorm(bias あり)"),
        Variant(
            "gelu",
            model={"activation": "gelu", "d_ff": None},
            note="GELU MLP、d_ff = 4d(パラメータ数ほぼ同じ)",
        ),
        Variant("mha", model={"n_kv_heads": 6}, note="MHA(kv ヘッド = 6)"),
        Variant(
            "untied", model={"tie_embeddings": False}, note="入出力 Embedding を分ける(+12.6M)"
        ),
    ],
    "data": [
        Variant("ja10", train=mix(0.1), note="英 0.9 : 日 0.1"),
        Variant("ja30", train=mix(0.3), note="英 0.7 : 日 0.3"),
    ],
    "train": [
        Variant("lr_half", train={"peak_lr": 5.0e-4}, note="lr 5e-4"),
        Variant("lr_double", train={"peak_lr": 2.0e-3}, note="lr 2e-3"),
        Variant(
            "lr_4x",
            train={"peak_lr": 4.0e-3},
            note="lr 4e-3(2e-3 が 1e-3 より良かったので上限を探す。後から追加)",
        ),
        Variant("wd0", train={"weight_decay": 0.0}, note="weight decay なし"),
        Variant("warmup_short", train={"warmup_steps": 50}, note="warmup 50 step"),
    ],
    "tokenizer": [
        tokenizer_variant(
            "v32k", 32768, "語彙 32K(本線の Tokenizer。このグループの基準。同じ文書サブセット)"
        ),
        tokenizer_variant("v16k", 16384, "語彙 16K"),
        tokenizer_variant("v64k", 65536 - 40, "語彙 64K(uint16 の上限内)"),
        tokenizer_variant("digit", 32768, "数字を 1 桁ずつ分割"),
        tokenizer_variant("cjk", 32768, "CJK を 1 文字ずつ分割"),
    ],
    "moe": [
        Variant(
            "moe8_top2",
            model={"moe_experts": 8, "moe_top_k": 2, "d_ff": 512},
            note="8 experts × d_ff 512、top-2。活性パラメータ = baseline(SwiGLU 1024)と同じ、総パラメータ 4 倍",
        ),
        Variant(
            "dense_ff4096",
            model={"d_ff": 4096},
            note="dense で MoE と総パラメータを揃える(d_ff 4096)",
        ),
    ],
    "confirm": [  # 22M で出た結論が 100M でも成り立つかを 100M トークンで確認(plan_11 の実験項目)。基準は scaling/base
        Variant(
            "base_lr2x",
            base_model="base",
            model={"max_seq_len": 512},
            train={"peak_lr": 1.2e-3, "batch_size": 8, "grad_accum_steps": 8},
            note="base、lr 6e-4 → 1.2e-3(幅に反比例の目安:22M で 2e-3 が良かった)",
        ),
        Variant(
            "base_recipe",
            base_model="base",
            model={"max_seq_len": 512, "n_kv_heads": 12},
            train={"peak_lr": 1.2e-3, "batch_size": 8, "grad_accum_steps": 8},
            note="base、lr 1.2e-3 + MHA(kv 12)。確定レシピ候補",
        ),
    ],
    "scaling": [
        Variant("tiny", base_model="tiny", model={"max_seq_len": 512}, note="12.8M"),
        Variant("abl", base_model="abl", note="22M(= architecture/baseline と同じ設定)"),
        Variant(
            "small",
            base_model="small",
            model={"max_seq_len": 512},
            train={"peak_lr": 8.0e-4, "batch_size": 8, "grad_accum_steps": 8},
            note="40M",
        ),
        Variant(
            "base",
            base_model="base",
            model={"max_seq_len": 512},
            train={"peak_lr": 6.0e-4, "batch_size": 8, "grad_accum_steps": 8},
            note="100.7M",
        ),
    ],
}


def run_name(group: str, variant: str, seed: int) -> str:
    return f"ablation_{group}_{variant}_s{seed}"


def find_experiment(name: str) -> Path | None:
    hits = sorted(p for p in EXP_DIR.glob(f"*_{name}") if p.is_dir())
    return hits[-1] if hits else None


def is_done(name: str) -> bool:
    exp = find_experiment(name)
    return exp is not None and (exp / "checkpoints" / "final" / "model.safetensors").exists()


def write_configs(group: str, v: Variant, seed: int, tokens: int) -> Path:
    model = yaml.safe_load((MODELS_DIR / f"{v.base_model}.yaml").read_text(encoding="utf-8"))
    model.update(v.model)
    model["name"] = f"{group}_{v.name}"
    model_path = ABL_DIR / "models" / f"{group}_{v.name}.yaml"
    model_path.write_text(
        yaml.safe_dump(model, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    train = copy.deepcopy(BASE_TRAIN)
    train.update(v.train)
    train["model_config"] = str(model_path.relative_to(PROJECT_ROOT))
    train["run_name"] = run_name(group, v.name, seed)
    train["total_tokens"] = tokens
    train["seed"] = seed
    train_path = ABL_DIR / f"{group}_{v.name}_s{seed}.yaml"
    header = f"# Phase 11 アブレーション(自動生成: scripts/phase11_ablation.py)。{group}/{v.name}: {v.note}\n"
    train_path.write_text(
        header + yaml.safe_dump(train, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return train_path


def data_ready(v: Variant) -> bool:
    for src in v.train.get("train_sources", []) + v.train.get("val_sources", []):
        if not (PROJECT_ROOT / src["path"]).exists():
            return False
    tok = v.train.get("tokenizer_path")
    return tok is None or (PROJECT_ROOT / tok).exists()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--group", choices=sorted(GROUPS))
    parser.add_argument("--only", default=None, help="この variant だけ")
    parser.add_argument("--tokens", type=int, default=TOKENS_DEFAULT)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="煙テスト用。final は保存されないので done 扱いにならない",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list:
        for g, vs in GROUPS.items():
            for v in vs:
                for s in v.seeds:
                    name = run_name(g, v.name, s)
                    print(f"{'done ' if is_done(name) else '     '} {name:<40} {v.note}")
        return
    if not args.group:
        parser.error("--group か --list が必要")

    ABL_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for v in GROUPS[args.group]:
        if args.only and v.name != args.only:
            continue
        for seed in v.seeds:
            name = run_name(args.group, v.name, seed)
            if is_done(name) and args.max_steps is None:
                print(f"skip (done): {name}")
                continue
            if not data_ready(v):
                print(
                    f"skip (data not ready): {name}  ← scripts/phase11_tokenizer_data.py を先に実行"
                )
                continue
            cfg_path = write_configs(args.group, v, seed, args.tokens)
            cmd = [
                "uv",
                "run",
                "python",
                "scripts/train.py",
                "--config",
                str(cfg_path),
                "--name",
                name,
            ]
            if args.max_steps:
                cmd += ["--max-steps", str(args.max_steps)]
            print(f"run: {' '.join(cmd)}")
            if args.dry_run:
                continue
            log = LOG_DIR / f"{name}.log"
            with log.open("a", encoding="utf-8") as f:
                rc = subprocess.run(
                    cmd, cwd=PROJECT_ROOT, stdout=f, stderr=subprocess.STDOUT
                ).returncode
            print(f"  → exit {rc}  (log: {log})")
            if rc != 0:
                print(
                    "  失敗。ログを確認して再実行すると続きから回る(done でない run だけ実行する)"
                )


if __name__ == "__main__":
    main()
