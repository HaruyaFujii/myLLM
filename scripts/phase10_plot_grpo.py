"""GRPO の学習曲線を並べて描く(Phase 10)。

uv run python scripts/phase10_plot_grpo.py experiments/<run>... --out experiments/<run>/grpo_curves.png

metrics.jsonl の train(移動平均)と held-out(サンプル平均)の報酬・正答率・応答長・KL を
run ごとに重ねる。lr の比較用。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.paths import configure_caches  # noqa: E402

configure_caches()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#8a63d2"]  # 固定順の categorical(dataviz 規約)
PANELS = [
    ("reward", "val_reward/heldout", "reward (correct + 0.5 x format)"),
    ("correct", "val_correct/heldout", "correct rate (sampled, T=1)"),
    ("response_len", "val_response_len/heldout", "mean response length (tokens)"),
    ("kl", "val_kl/heldout", "KL to reference (RSFT)"),
]


def load(run: Path) -> list[dict]:
    return [json.loads(line) for line in (run / "metrics.jsonl").open() if line.strip()]


def smooth(xs: list[float], k: int) -> np.ndarray:
    a = np.asarray(xs, dtype=float)
    if len(a) < k:
        return a
    return np.convolve(a, np.ones(k) / k, mode="valid")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smooth", type=int, default=10)
    args = parser.parse_args()

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ci, run in enumerate(args.runs):
        rows = load(run)
        color = COLORS[ci % len(COLORS)]
        label = run.name.replace("2026091", "")
        for ax, (train_key, val_key, title) in zip(axes.flat, PANELS, strict=True):
            tr = [(r["step"], r[train_key]) for r in rows if train_key in r]
            va = [(r["step"], r[val_key]) for r in rows if val_key in r]
            if tr:
                steps = (
                    [s for s, _ in tr][args.smooth - 1 :]
                    if len(tr) >= args.smooth
                    else [s for s, _ in tr]
                )
                ax.plot(
                    steps,
                    smooth([v for _, v in tr], args.smooth),
                    color=color,
                    lw=1.5,
                    label=f"{label} train",
                )
            if va:
                ax.plot(
                    [s for s, _ in va],
                    [v for _, v in va],
                    color=color,
                    lw=1.5,
                    ls="--",
                    marker="o",
                    ms=4,
                    label=f"{label} held-out",
                )
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("step")
            ax.grid(alpha=0.25)
    axes[0][0].legend(fontsize=7)
    fig.suptitle(
        "GRPO (Phase 10): solid = train batches (moving avg), dashed = held-out 20 tasks x 8 samples",
        fontsize=10,
    )
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
