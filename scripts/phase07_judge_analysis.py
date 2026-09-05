"""Judge ペア比較の事後分析(Phase 7 の実験):位置バイアスと長さバイアス。

eval.py が保存した eval.json の `judge.pairs`(応答本文と両順序の判定)を読み、
比較対象ごとの統計(myllm/evaluation/bias.py)を Markdown に書き、応答長の散布図を PNG にする。
Judge は呼ばないので、学習中でも実行できる。

uv run python scripts/phase07_judge_analysis.py --run experiments/20260905_v1_0          # 最新の eval を使う
uv run python scripts/phase07_judge_analysis.py --eval experiments/xxx/eval/<日時>/eval.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.paths import PROJECT_ROOT, configure_caches  # noqa: E402

configure_caches()

from myllm.evaluation.bias import (  # noqa: E402
    PairRecord,
    bias_report_markdown,
    group_by_rival,
)

# 図の色(dataviz の参照パレット。散布図は先頭 3 スロットまでが全ペアで識別可能)
COLOR_A_WINS = "#2a78d6"  # blue
COLOR_B_WINS = "#eb6834"  # orange
COLOR_TIE = "#1baf7a"  # aqua
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e6e5e1"
MARKER_SIZE_PT2 = 48  # matplotlib の s は pt^2。約 8px 径
MARKER_EDGE_PT = 1.0  # 重なりを見せるための surface 色のリング


def latest_eval_json(run: Path) -> Path:
    candidates = sorted((run / "eval").glob("*/eval.json"))
    for path in reversed(candidates):
        if "pairs" in json.loads(path.read_text(encoding="utf-8")).get("judge", {}):
            return path
    raise FileNotFoundError(
        f"{run}/eval/*/eval.json に judge.pairs を持つものがない(eval.py を --judge 付きで実行する)"
    )


def load_pairs(eval_json: Path) -> list[PairRecord]:
    data = json.loads(eval_json.read_text(encoding="utf-8"))
    pairs = data.get("judge", {}).get("pairs")
    if not pairs:
        raise ValueError(f"{eval_json} に judge.pairs がない")
    return [PairRecord.from_dict(p) for p in pairs]


def plot_lengths(pairs: list[PairRecord], out_png: Path) -> None:
    """比較対象ごとに (len_a, len_b) を最終判定で色分けした散布図。対角線より上は b が長い。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = group_by_rival(pairs)
    fig, axes = plt.subplots(
        1, len(groups), figsize=(4.8 * len(groups), 4.6), squeeze=False, facecolor=SURFACE
    )
    a_model = pairs[0].a_model
    for ax, (rival, group) in zip(axes[0], groups.items(), strict=True):
        ax.set_facecolor(SURFACE)
        limit = max(max(p.len_a, p.len_b) for p in group) * 1.05 + 1
        ax.plot([0, limit], [0, limit], color=GRID, linewidth=1.0, zorder=1)  # 同じ長さの線
        for label, color, winner in (
            (f"{a_model} wins", COLOR_A_WINS, "a"),
            (f"{rival} wins", COLOR_B_WINS, "b"),
            ("tie", COLOR_TIE, "tie"),
        ):
            xs = [p.len_a for p in group if p.final == winner]
            ys = [p.len_b for p in group if p.final == winner]
            if xs:
                ax.scatter(
                    xs,
                    ys,
                    s=MARKER_SIZE_PT2,
                    color=color,
                    edgecolors=SURFACE,
                    linewidths=MARKER_EDGE_PT,
                    label=f"{label} ({len(xs)})",
                    zorder=3,
                )
        ax.set_xlim(0, limit)
        ax.set_ylim(0, limit)
        # 図の文字は英語(matplotlib の既定フォントに日本語グリフがないため)
        ax.set_xlabel(f"response length of {a_model} (chars)", color=INK_SECONDARY)
        ax.set_ylabel(f"response length of {rival} (chars)", color=INK_SECONDARY)
        ax.set_title(f"Response length vs final verdict (n={len(group)})", color=INK, fontsize=11)
        ax.grid(True, color=GRID, linewidth=0.6, zorder=0)
        for spine in ax.spines.values():
            spine.set_color(GRID)
        ax.tick_params(colors=INK_SECONDARY)
        ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--run", type=Path, default=None, help="experiments/xxx(最新の eval を使う)"
    )
    parser.add_argument("--eval", type=Path, default=None, help="eval.json のパス")
    parser.add_argument("--out-dir", type=Path, default=None, help="既定は eval.json と同じ場所")
    args = parser.parse_args()
    if (args.run is None) == (args.eval is None):
        parser.error("--run か --eval のどちらか一方を指定する")
    eval_json = args.eval or latest_eval_json(PROJECT_ROOT / args.run)
    out_dir = args.out_dir or eval_json.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = load_pairs(eval_json)
    md = bias_report_markdown(pairs)
    print(md)
    md_path = out_dir / "judge_analysis.md"
    md_path.write_text(
        f"# Judge バイアス分析\n\n入力: `{eval_json}`\n\n{md}\n\n![応答長と判定](judge_length.png)\n",
        encoding="utf-8",
    )
    png_path = out_dir / "judge_length.png"
    plot_lengths(pairs, png_path)
    print(f"\nSaved: {md_path}\nSaved: {png_path}")


if __name__ == "__main__":
    main()
