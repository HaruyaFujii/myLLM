"""Phase 1:自作 autograd で XOR を学習する。

「予測を間違える → 誤差を計算 → 勾配を計算 → 重みを更新 → 少し賢くなる」のループを、
自分で書いた Value / MLP / Adam だけで回す。

使い方:
    uv run python scripts/phase01_xor.py
    uv run python scripts/phase01_xor.py --optimizer sgd --lr 0.5 --steps 2000
    uv run python scripts/phase01_xor.py --nonlin relu --hidden 8 --depth 6   # 勾配消失の観察
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.paths import configure_caches  # noqa: E402

configure_caches()  # matplotlib のキャッシュをプロジェクト内に置く(import より前に呼ぶ)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from myllm.autograd.loss import binary_cross_entropy  # noqa: E402
from myllm.autograd.nn import MLP  # noqa: E402
from myllm.autograd.optim import SGD, Adam, AdamW  # noqa: E402
from myllm.utils.experiment import ExperimentDir  # noqa: E402

# XOR:入力は {0,1}² を {-1,+1}² に写す(tanh の出力域と相性が良く、0 入力で重みが死なない)
XOR_INPUTS = [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]
XOR_TARGETS = [0.0, 1.0, 1.0, 0.0]


def build_optimizer(name: str, params, lr: float):
    if name == "sgd":
        return SGD(params, lr=lr)
    if name == "momentum":
        return SGD(params, lr=lr, momentum=0.9)
    if name == "adam":
        return Adam(params, lr=lr)
    if name == "adamw":
        return AdamW(params, lr=lr)
    raise ValueError(name)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--optimizer", choices=["sgd", "momentum", "adam", "adamw"], default="adam")
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--hidden", type=int, default=8, help="隠れ層のニューロン数")
    parser.add_argument("--depth", type=int, default=1, help="隠れ層の数")
    parser.add_argument("--nonlin", choices=["tanh", "relu"], default="tanh")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default="phase01_xor")
    args = parser.parse_args()

    model = MLP(2, [args.hidden] * args.depth + [1], nonlin=args.nonlin, seed=args.seed)
    opt = build_optimizer(args.optimizer, model.parameters(), args.lr)
    exp = ExperimentDir.create(args.name)
    exp.save_config(vars(args) | {"n_params": len(model.parameters())})
    print(
        f"MLP 2 -> {' -> '.join([str(args.hidden)] * args.depth)} -> 1  ({len(model.parameters())} params)"
    )
    print(f"optimizer={args.optimizer} lr={args.lr} steps={args.steps}")

    losses: list[float] = []
    for step in range(1, args.steps + 1):
        # 1. forward:4 サンプルすべての予測確率を出す
        probs = [model(x)[0].sigmoid() for x in XOR_INPUTS]
        # 2. loss
        loss = binary_cross_entropy(probs, XOR_TARGETS)
        # 3. backward:全パラメータの grad を計算(前ステップの grad はゼロに戻しておく)
        model.zero_grad()
        loss.backward()
        # 4. update
        opt.step()

        losses.append(loss.data)
        exp.log_metrics(step, loss=loss.data)
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(f"step {step:5d}  loss {loss.data:.5f}")

    print("\n予測(確率 → ラベル):")
    correct = 0
    for x, t in zip(XOR_INPUTS, XOR_TARGETS, strict=True):
        p = model(x)[0].sigmoid().data
        label = int(p > 0.5)
        correct += int(label == int(t))
        print(f"  x={x}  target={int(t)}  p={p:.4f}  pred={label}")
    print(f"accuracy {correct}/4")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(1, args.steps + 1), losses)
    ax.set_xlabel("step")
    ax.set_ylabel("BCE loss")
    ax.set_yscale("log")
    ax.set_title(
        f"XOR / {args.optimizer} lr={args.lr} / {args.nonlin} h={args.hidden} d={args.depth}"
    )
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(exp.path / "loss.png", dpi=120)
    exp.append_notes(
        f"# XOR\n\n- optimizer={args.optimizer} lr={args.lr} steps={args.steps} "
        f"nonlin={args.nonlin} hidden={args.hidden} depth={args.depth}\n"
        f"- final loss {losses[-1]:.5f}, accuracy {correct}/4"
    )
    print(f"\nSaved: {exp.path}")


if __name__ == "__main__":
    main()
