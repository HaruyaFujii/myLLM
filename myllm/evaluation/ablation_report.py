"""Phase 11:アブレーションの run を 1 表にまとめる。

uv run python -m myllm.evaluation.ablation_report                 # experiments/*_ablation_* をすべて
uv run python -m myllm.evaluation.ablation_report --group architecture --out notes/figs/ablation_architecture.md

各 run の最終 val loss(英 / 日 / 平均)、パラメータ数、tok/s を集め、グループごとに
**基準(baseline、seed 2 本)との差** と **seed 間のばらつき(基準 2 本の差の半分)** を並べる。
差がばらつきの 2 倍を超えるものに ★ を付ける(単純な目安。seed 2 本なので厳密な検定ではない)。
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from myllm.model.config import ModelConfig
from myllm.utils.paths import PROJECT_ROOT

NAME_RE = re.compile(r"ablation_(?P<group>[a-z]+)_(?P<variant>.+)_s(?P<seed>\d+)(?:_\d+)?$")


@dataclass
class RunResult:
    group: str
    variant: str
    seed: int
    path: Path
    n_params: int
    n_params_nonemb: int
    val_en: float
    val_ja: float
    val_mean: float
    tokens_seen: int
    tok_s: float
    done: bool


def load_run(path: Path) -> RunResult | None:
    m = NAME_RE.search(path.name)
    if not m:
        return None
    if not (path / "config.yaml").exists() or not (path / "metrics.jsonl").exists():
        return None  # 起動直後の run
    cfg = yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8"))
    mcfg = ModelConfig(**cfg["model"])
    rows = [
        json.loads(line) for line in (path / "metrics.jsonl").open(encoding="utf-8") if line.strip()
    ]
    val_rows = [r for r in rows if "val_loss" in r]
    if not val_rows:
        return None
    last = val_rows[-1]
    # MoE は val_loss に負荷分散損失が足されているので、cross-entropy(val_ce/...)があればそれを使う
    prefix = "val_ce/" if any(k.startswith("val_ce/") for k in last) else "val_loss/"
    en = next((v for k, v in last.items() if k.startswith(prefix + "en")), float("nan"))
    ja = next((v for k, v in last.items() if k.startswith(prefix + "ja")), float("nan"))
    speeds = [r["tokens_per_sec"] for r in rows if "tokens_per_sec" in r]
    tokens = max((r.get("tokens_seen", 0) for r in rows), default=0)
    return RunResult(
        group=m["group"],
        variant=m["variant"],
        seed=int(m["seed"]),
        path=path,
        n_params=mcfg.n_params(),
        n_params_nonemb=mcfg.n_params(include_embeddings=False),
        val_en=en,
        val_ja=ja,
        val_mean=(en + ja) / 2,
        tokens_seen=tokens,
        tok_s=sum(speeds) / len(speeds) if speeds else 0.0,
        done=(path / "checkpoints" / "final" / "model.safetensors").exists(),
    )


def bits_per_byte(run: RunResult, max_tokens: int = 1_000_000) -> dict[str, float]:
    """run の final checkpoint を自分の Tokenizer で val に当て、ソースごとの bits/byte を返す。

    語彙サイズが違う run 同士は loss/token では比べられない(Tokenizer グループ)。bits/byte は
    「同じバイト列をどれだけ短く符号化できるか」なので Tokenizer をまたいで比較できる。
    """
    import mlx.core as mx

    from myllm.evaluation.perplexity import evaluate_bin
    from myllm.model.mlx_impl.model import MyLLM
    from myllm.tokenizer.bpe import BPETokenizer

    cfg = yaml.safe_load((run.path / "config.yaml").read_text(encoding="utf-8"))
    mcfg = ModelConfig(**cfg["model"])
    mcfg.fast_attention = True
    model = MyLLM(mcfg)
    weights = mx.load(str(run.path / "checkpoints" / "final" / "model.safetensors"))
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    tok = BPETokenizer.load(
        PROJECT_ROOT / cfg["train"].get("tokenizer_path", "data/tokenizer/myllm-32k.json")
    )
    out = {}
    for src in cfg["train"]["val_sources"]:
        r = evaluate_bin(
            model,
            PROJECT_ROOT / src["path"],
            seq_len=int(cfg["train"]["seq_len"]),
            name=src["name"],
            max_tokens=max_tokens,
            tokenizer=tok,
        )
        out[src["name"]] = float(r.bits_per_byte) if r.bits_per_byte is not None else float("nan")
    return out


def bits_per_byte_table(runs: list[RunResult]) -> str:
    lines = ["| variant | vocab | bits/byte en | bits/byte ja | mean |", "|---|---|---|---|---|"]
    for r in sorted(runs, key=lambda x: x.variant):
        if not r.done:
            continue
        bpb = bits_per_byte(r)
        vals = list(bpb.values())
        cfg = yaml.safe_load((r.path / "config.yaml").read_text(encoding="utf-8"))
        lines.append(
            f"| {r.variant} | {cfg['model']['vocab_size']:,} | "
            + " | ".join(f"{v:.4f}" for v in vals)
            + f" | {sum(vals) / len(vals):.4f} |"
        )
    return "\n".join(lines)


def collect(exp_root: Path, group: str | None = None) -> list[RunResult]:
    out = []
    for p in sorted(exp_root.glob("*_ablation_*")):
        r = load_run(p)
        if r and (group is None or r.group == group):
            out.append(r)
    return out


def summarize_group(runs: list[RunResult], baseline: str = "baseline") -> str:
    """1 グループの markdown 表。基準は baseline(なければ最初の variant)の seed 平均。"""
    by_variant: dict[str, list[RunResult]] = {}
    for r in runs:
        by_variant.setdefault(r.variant, []).append(r)
    base_name = baseline if baseline in by_variant else next(iter(by_variant))
    base = by_variant[base_name]
    base_mean = sum(r.val_mean for r in base) / len(base)
    base_en = sum(r.val_en for r in base) / len(base)
    base_ja = sum(r.val_ja for r in base) / len(base)
    noise = (
        (max(r.val_mean for r in base) - min(r.val_mean for r in base)) / 2
        if len(base) > 1
        else float("nan")
    )

    lines = [
        f"基準 = `{base_name}`(seed {len(base)} 本、val 平均 {base_mean:.4f}、seed 間のばらつき ±{noise:.4f})。"
        "★ = 差がばらつきの 2 倍を超える。",
        "",
        "| variant | seed | params | val en | val ja | val mean | Δ mean | tok/s | done |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, rs in by_variant.items():
        for r in sorted(rs, key=lambda x: x.seed):
            d = r.val_mean - base_mean
            star = "★" if noise == noise and abs(d) > 2 * noise and name != base_name else ""
            lines.append(
                f"| {name} | {r.seed} | {r.n_params / 1e6:.1f}M | {r.val_en:.4f} | {r.val_ja:.4f} | {r.val_mean:.4f} "
                f"| {d:+.4f} {star} | {r.tok_s:,.0f} | {'✓' if r.done else '…'} |"
            )
    lines.append("")
    lines.append(f"(基準の val en {base_en:.4f} / ja {base_ja:.4f})")
    return "\n".join(lines)


BASELINE_OF = {"tokenizer": "v32k", "scaling": "abl", "confirm": "base"}
SHARES_SCALING_BASE = ("confirm",)  # scaling/base(lr 6e-4、GQA)を基準に借りる
SHARES_ARCH_BASELINE = (
    "data",
    "train",
    "moe",
)  # architecture/baseline と同じ設定なのでそれを基準に借りる


def build_report(runs: list[RunResult]) -> str:
    groups: dict[str, list[RunResult]] = {}
    for r in runs:
        groups.setdefault(r.group, []).append(r)
    arch_base = [r for r in groups.get("architecture", []) if r.variant == "baseline"]
    scaling_base = [r for r in groups.get("scaling", []) if r.variant == "base"]
    parts = ["# Phase 11 アブレーション(自動生成: myllm/evaluation/ablation_report.py)", ""]
    for g, rs in groups.items():
        if g in SHARES_ARCH_BASELINE and arch_base:
            rs = arch_base + rs
        if g in SHARES_SCALING_BASE and scaling_base:
            rs = scaling_base + rs
        parts += [f"## {g}", "", summarize_group(rs, BASELINE_OF.get(g, "baseline")), ""]
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--experiments", type=Path, default=PROJECT_ROOT / "experiments")
    parser.add_argument("--group", default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--bits-per-byte",
        action="store_true",
        help="tokenizer グループの bits/byte を計算して付ける(1 run 約 1 分)",
    )
    args = parser.parse_args()
    runs = collect(args.experiments, args.group)
    if args.group in SHARES_SCALING_BASE:
        runs = [r for r in collect(args.experiments, "scaling") if r.variant == "base"] + runs
    if args.group in SHARES_ARCH_BASELINE:
        runs = [
            r for r in collect(args.experiments, "architecture") if r.variant == "baseline"
        ] + runs
    if not runs:
        print("run がない")
        return
    text = build_report(runs)
    if args.group:
        # 指定グループのセクションだけ残す(基準の借用で architecture も混ざるため)
        parts = text.split("\n## ")
        text = parts[0] + "".join("\n## " + p for p in parts[1:] if p.startswith(args.group))
    tok_runs = [r for r in runs if r.group == "tokenizer"]
    if args.bits_per_byte and tok_runs:
        text += (
            "\n## tokenizer: bits/byte(Tokenizer をまたいで比較できる指標)\n\n"
            + bits_per_byte_table(tok_runs)
            + "\n"
        )
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
