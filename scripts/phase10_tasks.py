"""検証可能タスクを生成する(Phase 10)。

uv run python scripts/phase10_tasks.py --n 2000 --out data/processed/reasoning/

各カテゴリ × 日英 × n 問を作り、train / held-out に分けて JSONL で出す。
**logic は学習に使わず汎化の測定用に取っておく**(plan_10 の実験項目)。
思考過程はテンプレート生成なので Qwen を使わない(`notes/phase10_reasoning.md` 参照)。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from myllm.posttrain.tasks import arithmetic, counting, logic, sorting  # noqa: E402
from myllm.utils.paths import DATA_DIR, configure_caches  # noqa: E402

configure_caches()

TRAIN_MODULES = {"arithmetic": arithmetic, "counting": counting, "sorting": sorting}
HELDOUT_ONLY = {"logic": logic}
HELDOUT_PER_CATEGORY = 200  # 評価用に各カテゴリから取り分ける数(plan_10)


def write(path: Path, tasks: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--n", type=int, default=2000, help="カテゴリ × 言語ごとの問題数")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "processed" / "reasoning")
    parser.add_argument("--max-digits", type=int, default=2, help="算術の桁数")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    train, held = [], []
    for name, mod in TRAIN_MODULES.items():
        for li, lang in enumerate(("en", "ja")):
            rng = np.random.default_rng(args.seed + hash(name) % 1000 + li)
            kw = {"max_digits": args.max_digits} if name == "arithmetic" else {}
            tasks = mod.generate(args.n + HELDOUT_PER_CATEGORY, rng, lang, **kw)
            held.extend(tasks[:HELDOUT_PER_CATEGORY])
            train.extend(tasks[HELDOUT_PER_CATEGORY:])
    for name, mod in HELDOUT_ONLY.items():
        for li, lang in enumerate(("en", "ja")):
            rng = np.random.default_rng(args.seed + hash(name) % 1000 + li)
            held.extend(mod.generate(HELDOUT_PER_CATEGORY, rng, lang))

    write(args.out / "train.jsonl", train)
    write(args.out / "heldout.jsonl", held)
    print(f"train   {len(train):>6} 問 → {args.out / 'train.jsonl'}")
    print(f"        {dict(Counter(t.category for t in train))}")
    print(f"heldout {len(held):>6} 問 → {args.out / 'heldout.jsonl'}")
    print(f"        {dict(Counter(t.category for t in held))}")
    print("        logic は学習に使わない(汎化の測定用)")


if __name__ == "__main__":
    main()
