"""Phase 11:スケーリング則のフィットと図。

uv run python scripts/phase11_scaling.py --out notes/figs/scaling.png

experiments/*_ablation_scaling_* の最終 val loss を、非埋め込みパラメータ数 N に対して
    L(N) = E + A · N^(−α)
でフィットする(D = 100M トークン固定)。3 パラメータを 4 点で決めるので目安。
log-log の直線性(L − E vs N)と α を出す。Kaplan 2020 の相場は α ≈ 0.07(0.05〜0.1)。
参考として v0.2(40M、400M tok)と v1.0(101M、1.5B tok)も D が違う点として図に載せる。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.paths import PROJECT_ROOT, configure_caches  # noqa: E402

configure_caches()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from myllm.evaluation.ablation_report import collect  # noqa: E402

COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
REFERENCE_RUNS = {  # 参考点(D が違う)
    "v0.2 (400M tok)": "experiments/20260905_v0_2",
    "v1.0 (1.5B tok)": "experiments/20260905_v1_0",
}


def power_law(n: np.ndarray, e: float, a: float, alpha: float) -> np.ndarray:
    return e + a * n ** (-alpha)


def fit_power_law(n: np.ndarray, loss: np.ndarray) -> tuple[float, float, float]:
    """L = E + A·N^(−α) を最小二乗で当てる。

    E を格子で走査し、各 E について log(L − E) = log A − α log N を直線回帰(閉形式)、
    残差が最小の E を採る。scipy を使わない(依存を増やさない)。
    """
    best = (float("inf"), 0.0, 0.0, 0.0)
    log_n = np.log(n)
    for e in np.linspace(0.0, loss.min() - 1e-3, 2000):
        y = np.log(loss - e)
        slope, intercept = np.polyfit(log_n, y, 1)
        resid = float(np.sum((y - (slope * log_n + intercept)) ** 2))
        if resid < best[0]:
            best = (resid, e, float(np.exp(intercept)), float(-slope))
    return best[1], best[2], best[3]


def final_val(run: Path) -> float | None:
    rows = [json.loads(line) for line in (run / "metrics.jsonl").open() if line.strip()]
    vals = [r["val_loss"] for r in rows if "val_loss" in r]
    return vals[-1] if vals else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "notes" / "figs" / "scaling.png")
    args = parser.parse_args()

    runs = [r for r in collect(PROJECT_ROOT / "experiments", "scaling") if r.done]
    if len(runs) < 3:
        print(f"scaling の run が {len(runs)} 本しかない(3 本以上必要)")
        return
    runs.sort(key=lambda r: r.n_params_nonemb)
    n = np.array([r.n_params_nonemb for r in runs], dtype=float)
    loss = np.array([r.val_mean for r in runs])
    e, a, alpha = fit_power_law(n, loss)
    pred = power_law(n, e, a, alpha)
    print("| model | N (non-emb) | N (total) | val loss | fit |")
    print("|---|---|---|---|---|")
    for r, p in zip(runs, pred, strict=True):
        print(
            f"| {r.variant} | {r.n_params_nonemb / 1e6:.1f}M | {r.n_params / 1e6:.1f}M | {r.val_mean:.4f} | {p:.4f} |"
        )
    print(f"\nL(N) = {e:.3f} + {a:.2f} · N^(−{alpha:.3f})   (D = 100M tokens)")
    # Kaplan 2020 と比べるための E = 0 の純粋なべき乗則(log L = log A − α log N)
    slope0, icpt0 = np.polyfit(np.log(n), np.log(loss), 1)
    print(
        f"E = 0 で当てると L = {np.exp(icpt0):.2f} · N^(−{-slope0:.3f})(Kaplan の α_N ≈ 0.076 と比較する値)"
    )
    # 2 倍のパラメータで loss がどれだけ下がるか(実用的な読み方)
    print(
        f"N を 2 倍にすると L − E は {2 ** (-alpha):.3f} 倍(= {(1 - 2 ** (-alpha)) * 100:.1f}% 減)"
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))
    grid = np.logspace(np.log10(n.min() / 1.5), np.log10(n.max() * 3), 100)
    ax.plot(
        grid,
        power_law(grid, e, a, alpha),
        color=COLORS[0],
        lw=1.5,
        label=f"fit: {e:.2f} + {a:.1f}·N^-{alpha:.3f}",
    )
    ax.scatter(n, loss, color=COLORS[0], s=36, zorder=3, label="D = 100M tokens (this phase)")
    for r in runs:
        ax.annotate(
            r.variant,
            (r.n_params_nonemb, r.val_mean),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )
    for i, (label, path) in enumerate(REFERENCE_RUNS.items()):
        p = PROJECT_ROOT / path
        if not p.exists():
            continue
        v = final_val(p)
        import yaml

        from myllm.model.config import ModelConfig

        mcfg = ModelConfig(**yaml.safe_load((p / "config.yaml").read_text())["model"])
        if v is not None:
            ax.scatter(
                [mcfg.n_params(include_embeddings=False)],
                [v],
                color=COLORS[1 + i % 2],
                marker="^",
                s=40,
                zorder=3,
                label=label,
            )
    ax.set_xscale("log")
    ax.set_xlabel("non-embedding parameters N")
    ax.set_ylabel("val loss (en/ja mean)")
    ax.set_title("Scaling: val loss vs parameters (seq 512, en 0.8 : ja 0.2)", fontsize=10)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
