"""reasoning SFT の学習データを作る(Phase 10)。

uv run python scripts/phase10_rsft_data.py

入力:`data/processed/reasoning/train.jsonl`(scripts/phase10_tasks.py の出力、思考はテンプレート)
出力(`data/processed/reasoning/`):
  rsft_train.jsonl : 「問題 → <|think|>手順<|/think|>答え」の会話。SFTDataset がそのまま読める
  rsft_val.jsonl   : 上と同じ形式の val(train から取り分ける。held-out は最終評価に残す)
  rsft_replay.jsonl: **Phase 8 の SFT データから抜いた会話**。reasoning だけで学習すると
                     一般的な会話能力を忘れる(catastrophic forgetting)ので、学習データの
                     約 20% を Phase 8 のデータにする(plan_10)。抜き方は Phase 8 と同じ
                     混合比(ファイルの行数に比例)。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from myllm.posttrain.format import task_to_messages  # noqa: E402
from myllm.utils.paths import DATA_DIR, configure_caches  # noqa: E402

configure_caches()

PHASE8_SOURCES = [
    "en_smoltalk",
    "en_oasst2",
    "ja_oasst2",
    "ja_dolly",
]  # configs/train/sft_v1_0.yaml
REPLAY_FRACTION = 0.2  # 学習データ全体に占める Phase 8 データの割合


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def to_conversation(task: dict) -> dict:
    return {
        "id": task["id"],
        "source": "reasoning",
        "category": task["category"],
        "lang": task["lang"],
        "messages": task_to_messages(task["prompt"], task["thought"], task["answer"]),
    }


def sample_replay(n_total: int, rng: np.random.Generator, raw_dir: Path) -> list[dict]:
    """Phase 8 の 4 ソースから、行数に比例した件数を無作為に抜く。"""
    files = {name: read_jsonl(raw_dir / f"{name}.jsonl") for name in PHASE8_SOURCES}
    n_all = sum(len(v) for v in files.values())
    out: list[dict] = []
    for rows in files.values():
        k = round(n_total * len(rows) / n_all)
        idx = rng.choice(len(rows), size=k, replace=False)
        out.extend(rows[i] for i in sorted(idx))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--reasoning-dir", type=Path, default=DATA_DIR / "processed" / "reasoning")
    parser.add_argument("--sft-dir", type=Path, default=DATA_DIR / "raw" / "sft")
    parser.add_argument("--n-val", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    tasks = read_jsonl(args.reasoning_dir / "train.jsonl")
    order = rng.permutation(len(tasks))
    val = [to_conversation(tasks[i]) for i in order[: args.n_val]]
    train = [to_conversation(tasks[i]) for i in order[args.n_val :]]
    # replay / (train + replay) = REPLAY_FRACTION
    n_replay = round(len(train) * REPLAY_FRACTION / (1 - REPLAY_FRACTION))
    replay = sample_replay(n_replay, rng, args.sft_dir)

    write_jsonl(args.reasoning_dir / "rsft_train.jsonl", train)
    write_jsonl(args.reasoning_dir / "rsft_val.jsonl", val)
    write_jsonl(args.reasoning_dir / "rsft_replay.jsonl", replay)
    print(f"rsft_train  {len(train):>6} 会話  {dict(Counter(c['category'] for c in train))}")
    print(f"rsft_val    {len(val):>6} 会話")
    print(f"rsft_replay {len(replay):>6} 会話  {dict(Counter(c['source'] for c in replay))}")
    print(f"例: {json.dumps(train[0]['messages'], ensure_ascii=False)}")


if __name__ == "__main__":
    main()
