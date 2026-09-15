"""選好データの量と DPO の効果の関係を測る(Phase 9 の実験)。

ラベル付けは追記式なので、途中でこれを回せば「今あるペア数で効果が出るか」が分かる。
伸びが止まった時点でラベル付けを打ち切れる(打ち切り点を先に決めずに済む)。

uv run python scripts/phase09_curve.py --pairs data/processed/preference/train.jsonl --sizes 500 1000 2000

各サイズで train/val に分け(プロンプト単位。同じプロンプトのペアが両側に入ると漏れる)、
DPO を短く回し、val の reward accuracy と margin を記録する。結果は JSONL に追記。
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.paths import PROJECT_ROOT, configure_caches  # noqa: E402

configure_caches()

VAL_FRACTION = 0.15
MIN_VAL_PAIRS = 50  # これ未満だと精度の分解能が粗すぎて判定できない(パイロットの教訓)


def load_or_make_val_ids(rows: list[dict], path: Path, seed: int) -> set[str]:
    """val に使うプロンプト id を固定する。

    データは追記され続けるので、そのつど選び直すと **測定のたびに val が変わり、回をまたいで曲線を
    比較できない**。一度選んだ id をファイルに保存して使い回す。
    """
    if path.exists():
        return {ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()}
    ids = sorted({r["id"] for r in rows})
    random.Random(seed).shuffle(ids)
    val_ids = set(ids[: max(1, int(len(ids) * VAL_FRACTION))])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(sorted(val_ids)) + "\n", encoding="utf-8")
    print(f"  val のプロンプト id を {len(val_ids)} 件選んで {path} に固定した")
    return val_ids


def split_by_prompt(rows: list[dict], seed: int = 0) -> tuple[list[dict], list[dict]]:
    """プロンプト単位で train / val に分ける。

    **val はデータ全体から一度だけ切り、どのサイズでも同じものを使う。** サイズごとに切り直すと
    各点が別々の問題を解くことになり、曲線として比較できない(2026-09-14 に一度これで誤った)。
    """
    ids = sorted({r["id"] for r in rows})
    random.Random(seed).shuffle(ids)
    n_val_ids = max(1, int(len(ids) * VAL_FRACTION))
    val_ids = set(ids[:n_val_ids])
    return [r for r in rows if r["id"] not in val_ids], [r for r in rows if r["id"] in val_ids]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


CONFIG_TEMPLATE = """run_name: {run_name}
model_config: configs/model/base.yaml
init_from: {init_from}
data_format: preference
train_sources:
  - {{name: preference, path: {train_path}}}
val_sources:
  - {{name: preference, path: {val_path}}}
seq_len: 1024
batch_size: 4
grad_accum_steps: 2
total_tokens: {total_tokens}
peak_lr: 2.0e-6
min_lr_ratio: 0.1
warmup_steps: 5
schedule: cosine
weight_decay: 0.0
betas: [0.9, 0.95]
eps: 1.0e-8
grad_clip: 1.0
dpo_beta: {beta}
dpo_label_smoothing: {label_smoothing}
dtype: bfloat16
fast_attention: true
fast_kernels: true
compile: true
mlx_cache_limit_gb: 4
log_every: 20
eval_every: {eval_every}
eval_batches: {eval_batches}
checkpoint_every: 0
keep_last_checkpoints: 1
seed: 0
"""


def run_one(pool: list[dict], val: list[dict], size: int, args, workdir: Path) -> dict | None:
    """固定の val に対して、train を先頭 size 件に絞って DPO を回す。"""
    train = pool[:size]
    if len(train) < 50:
        print(f"  size {size}: train {len(train)} ペアは少なすぎるので飛ばす")
        return None
    train_path, val_path = workdir / f"tr_{size}.jsonl", workdir / f"va_{size}.jsonl"
    write_jsonl(train_path, train)
    write_jsonl(val_path, val)
    tokens_per_step = 4 * 2 * 1024
    steps = max(20, len(train) * args.epochs // 8)
    cfg_path = workdir / f"cfg_{size}.yaml"
    cfg_path.write_text(
        CONFIG_TEMPLATE.format(
            run_name=f"dpo_curve_{size}",
            init_from=args.init_from,
            train_path=train_path,
            val_path=val_path,
            total_tokens=steps * tokens_per_step,
            beta=args.beta,
            label_smoothing=args.label_smoothing,
            eval_every=max(10, steps // 5),
            eval_batches=max(3, len(val) // 8),
        ),
        encoding="utf-8",
    )
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            "uv",
            "run",
            "python",
            "scripts/train.py",
            "--config",
            str(cfg_path),
            "--name",
            f"dpo_curve_{size}",
        ],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
    )
    if proc.returncode != 0:
        print(f"  size {size}: 学習が失敗\n{proc.stdout[-800:]}\n{proc.stderr[-400:]}")
        return None
    if not args.keep_checkpoints:
        # 測定用の run は checkpoint を残さない(1 点あたり 1.3GB あり、すぐ 10GB を超える)
        for ckpt in (PROJECT_ROOT / "experiments").glob(f"*_dpo_curve_{size}/checkpoints"):
            shutil.rmtree(ckpt, ignore_errors=True)
    final = [ln for ln in proc.stdout.splitlines() if ln.startswith("final eval:")]
    if not final:
        print(f"  size {size}: final eval が出ていない")
        return None
    metrics = {}
    for part in final[-1].replace("final eval:", "").split():
        if "/" in part or part.startswith("val_"):
            key = part
        else:
            try:
                metrics[key] = float(part)
            except (ValueError, NameError):
                pass
    row = {
        "pairs": size + len(val),
        "train": len(train),
        "val": len(val),
        "steps": steps,
        "seconds": time.perf_counter() - t0,
        "beta": args.beta,
        "label_smoothing": args.label_smoothing,
        **{k.split("/")[0]: v for k, v in metrics.items() if k.startswith("val_")},
    }
    print(
        f"  size {size:>5}: val_loss {row.get('val_loss', float('nan')):.4f}  "
        f"accuracy {row.get('val_reward_accuracy', float('nan')):.3f}  "
        f"margin {row.get('val_reward_margin', float('nan')):+.4f}  ({row['seconds']:.0f}s)"
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--pairs", type=Path, default=PROJECT_ROOT / "data/processed/preference/train.jsonl"
    )
    parser.add_argument("--sizes", type=int, nargs="+", required=True)
    parser.add_argument("--init-from", default="experiments/20260907_sft_v1_0/checkpoints/final")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--keep-checkpoints",
        action="store_true",
        help="測定用 run の checkpoint を残す(既定は削除。1 点 1.3GB で溜まるため)",
    )
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "experiments/dpo_curve.jsonl")
    parser.add_argument(
        "--val-ids",
        type=Path,
        default=PROJECT_ROOT / "data/processed/preference/val_prompt_ids.txt",
        help="val に使うプロンプト id。無ければ作る。回をまたいで曲線を比較するために固定する",
    )
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.pairs.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    val_ids = load_or_make_val_ids(rows, args.val_ids, args.seed)
    pool = [r for r in rows if r["id"] not in val_ids]
    val = [r for r in rows if r["id"] in val_ids]
    print(f"選好データ {len(rows)} ペア({len({r['id'] for r in rows})} プロンプト)")
    print(
        f"  val は全サイズ共通で {len(val)} ペア({len({r['id'] for r in val})} プロンプト)、"
        f"train の母数 {len(pool)} ペア"
    )
    if len(val) < MIN_VAL_PAIRS:
        raise SystemExit(f"val が {len(val)} ペアしかない(最低 {MIN_VAL_PAIRS})")
    results = []
    with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / ".tmp") as tmp:
        for size in args.sizes:
            if size > len(pool):
                print(f"  size {size}: train の母数が足りない({len(pool)} ペア)")
                continue
            r = run_one(pool, val, size, args, Path(tmp))
            if r:
                results.append(r)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n{len(results)} 点を {args.out} に追記")


if __name__ == "__main__":
    main()
