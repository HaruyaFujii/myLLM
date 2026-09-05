"""選好ラベル用のプロンプト集合を SFT データから作る(Phase 9)。

uv run python scripts/phase09_prompts.py --n 5000 --out data/processed/preference/prompts.jsonl

data/raw/sft/*.jsonl(Phase 8 の SFT データ)から、1 ターン目の user 発話を重複なく英 7 : 日 3 で n 件選ぶ。
出力は scripts/phase09_sample.py の入力になる。Qwen で生成する多様な指示(plan_09)は 27B が使えるようになってから足す。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.paths import DATA_DIR, configure_caches  # noqa: E402

configure_caches()

from myllm.posttrain.sample import select_prompts  # noqa: E402
from myllm.posttrain.sft_dataset import iter_jsonl  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sft-dir", type=Path, default=DATA_DIR / "raw" / "sft")
    parser.add_argument(
        "--out", type=Path, default=DATA_DIR / "processed" / "preference" / "prompts.jsonl"
    )
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--en-ratio", type=float, default=0.7)
    parser.add_argument("--max-chars", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    files = sorted(args.sft_dir.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"{args.sft_dir} に SFT データがない(scripts/phase08_data.py)")
    prompts = select_prompts(
        iter_jsonl(files),
        args.n,
        seed=args.seed,
        lang_ratio={"en": args.en_ratio, "ja": 1.0 - args.en_ratio},
        max_chars=args.max_chars,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in prompts:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    langs = Counter(r["lang"] for r in prompts)
    sources = Counter(r["source"] for r in prompts)
    print(f"{len(prompts)} prompts → {args.out}")
    print(f"  lang: {dict(langs)}")
    print(f"  source: {dict(sources)}")
    lengths = sorted(len(r["messages"][-1]["content"]) for r in prompts)
    print(f"  user 発話の文字数: 中央値 {lengths[len(lengths) // 2]}, 最大 {lengths[-1]}")


if __name__ == "__main__":
    main()
