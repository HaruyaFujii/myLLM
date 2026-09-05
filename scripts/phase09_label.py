"""Constitution に基づく AI 選好ラベル付け(Phase 9、RLAIF)。

uv run python scripts/phase09_label.py --samples data/processed/preference/samples.jsonl --out data/processed/preference/train.jsonl --judge ollama
uv run python scripts/phase09_label.py ... --without concise            # 原則を 1 つ外して再ラベル(「性格」を変える実験)
uv run python scripts/phase09_label.py ... --no-swap                    # 位置スワップなし(Judge 呼び出し半減、位置は乱数)

入力は scripts/phase09_sample.py の出力。出力の各行:{"id", "prompt", "chosen", "rejected", "judge", "reason", ...}。
既にある id は飛ばすので中断・再開できる。Judge の応答は sqlite にキャッシュされる。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.paths import PROJECT_ROOT, configure_caches  # noqa: E402

configure_caches()

import yaml  # noqa: E402

from myllm.evaluation.judge.factory import JUDGE_KINDS, build_judge  # noqa: E402
from myllm.posttrain.constitution import Constitution, PrincipledJudge  # noqa: E402
from myllm.posttrain.label import label_to_jsonl  # noqa: E402
from myllm.posttrain.sft_dataset import iter_jsonl  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--judge", choices=list(JUDGE_KINDS), default="ollama")
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "eval" / "default.yaml"
    )
    parser.add_argument(
        "--constitution", type=Path, default=PROJECT_ROOT / "configs" / "constitution.yaml"
    )
    parser.add_argument(
        "--principles", default=None, help="使う原則の id をカンマ区切りで(順序 = 優先順)"
    )
    parser.add_argument("--without", default=None, help="除く原則の id をカンマ区切りで")
    parser.add_argument("--pairs-per-prompt", type=int, default=2)
    parser.add_argument("--no-swap", action="store_true", help="位置スワップをしない(1 ペア 1 回)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    constitution = Constitution.load(args.constitution)
    if args.principles:
        constitution = constitution.select(args.principles.split(","))
    if args.without:
        constitution = constitution.without(*args.without.split(","))
    jcfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))["judge"]
    base_judge, backend = build_judge(args.judge, jcfg, PROJECT_ROOT)
    judge = PrincipledJudge(base_judge, constitution)
    print(f"judge: {judge.name}")
    n_prompts, n_pairs = label_to_jsonl(
        judge,
        iter_jsonl([args.samples]),
        args.out,
        args.pairs_per_prompt,
        swap=not args.no_swap,
        seed=args.seed,
        limit=args.limit,
    )
    print(f"{n_prompts} prompts → {n_pairs} preference pairs → {args.out}")
    if hasattr(backend, "cost_usd"):
        print(f"claude -p 呼び出し {backend.calls} 回、推定 ${backend.cost_usd:.2f} 相当")


if __name__ == "__main__":
    main()
