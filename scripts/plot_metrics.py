"""metrics.jsonl から学習曲線を描く。

uv run python scripts/plot_metrics.py experiments/20260904_v0_1
uv run python scripts/plot_metrics.py experiments/20260904_v0_1 experiments/20260904_v0_2   # 重ねて比較
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.paths import configure_caches  # noqa: E402

configure_caches()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from myllm.utils.experiment import ExperimentDir  # noqa: E402


def series(rows: list[dict], key: str) -> tuple[list[int], list[float]]:
    xs, ys = [], []
    for r in rows:
        if key in r and r[key] is not None:
            xs.append(r["step"])
            ys.append(r[key])
    return xs, ys


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument(
        "--out", type=Path, default=None, help="出力 PNG(既定は最初の run の training_curves.png)"
    )
    parser.add_argument("--smooth", type=int, default=10, help="train loss の移動平均の窓")
    args = parser.parse_args()

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax_loss, ax_lr, ax_gn, ax_tps = axes.ravel()
    for run in args.runs:
        exp = ExperimentDir.open(run)
        rows = exp.read_metrics()
        name = exp.path.name
        xs, ys = series(rows, "loss")
        if xs:
            k = max(1, min(args.smooth, len(ys)))
            sm = [
                sum(ys[max(0, i - k + 1) : i + 1]) / len(ys[max(0, i - k + 1) : i + 1])
                for i in range(len(ys))
            ]
            ax_loss.plot(xs, sm, label=f"{name} train", alpha=0.8)
        for key in sorted({k for r in rows for k in r if k.startswith("val_loss")}):
            vx, vy = series(rows, key)
            ax_loss.plot(vx, vy, "o-", ms=3, label=f"{name} {key}")
        for ax, key in ((ax_lr, "lr"), (ax_gn, "grad_norm"), (ax_tps, "tokens_per_sec")):
            x, y = series(rows, key)
            if x:
                ax.plot(x, y, label=name, alpha=0.8)
    ax_loss.set_title("loss (nats)")
    ax_loss.set_yscale("log")
    ax_loss.legend(fontsize=7)
    ax_lr.set_title("learning rate")
    ax_gn.set_title("grad norm")
    ax_tps.set_title("tokens / sec")
    for ax in axes.ravel():
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out = args.out or (Path(args.runs[0]) / "training_curves.png")
    fig.savefig(out, dpi=120)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
