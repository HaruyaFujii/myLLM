"""Phase 1:同じ MLP を「自作 autograd」「PyTorch」「MLX」で学習し、勾配と loss を突き合わせる。

同じ初期重み・同じデータ・同じ AdamW 設定で 3 実装を回す。
  - ステップ 0 の勾配が一致する → 自作 backward が正しい
  - 200 ステップの loss 曲線が重なる → 自作 AdamW が正しい
差が出る場所は「浮動小数点の精度」だけになるはず(自作は float64、MLX は float32)。

3 つの autograd の作法の違い(notes/phase01_backprop.md §5):
  自作 / PyTorch : loss.backward() で各パラメータの .grad に勾配が溜まる(状態を持つ)
  MLX            : nn.value_and_grad(model, loss_fn) が「損失と勾配を返す関数」を作る(関数変換)

使い方:
    uv run python scripts/phase01_compare.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.paths import configure_caches  # noqa: E402

configure_caches()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlx.core as mx  # noqa: E402
import mlx.nn as mnn  # noqa: E402
import mlx.optimizers as moptim  # noqa: E402
import torch  # noqa: E402
import torch.nn as tnn  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

from myllm.autograd.loss import mse  # noqa: E402
from myllm.autograd.nn import MLP  # noqa: E402
from myllm.autograd.optim import AdamW  # noqa: E402
from myllm.utils.experiment import ExperimentDir  # noqa: E402
from myllm.utils.seed import set_seed  # noqa: E402

# --- 実験設定 --------------------------------------------------------------
N_SAMPLES = 64
LAYERS = [16, 16, 1]
STEPS = 200
LR = 1e-2
WEIGHT_DECAY = 1e-2
SEED = 0


def make_data(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """2 入力 1 出力の回帰問題。y = sin(x1) + 0.5 x2² + ノイズ。"""
    x = rng.uniform(-2.0, 2.0, size=(N_SAMPLES, 2))
    y = np.sin(x[:, 0]) + 0.5 * x[:, 1] ** 2 + 0.05 * rng.standard_normal(N_SAMPLES)
    return x, y


# --- PyTorch 版 ---------------------------------------------------------------


class TorchMLP(tnn.Module):
    def __init__(self, weights: list[tuple[np.ndarray, np.ndarray]]) -> None:
        super().__init__()
        self.layers = tnn.ModuleList()
        for w, b in weights:
            lin = tnn.Linear(w.shape[1], w.shape[0], dtype=torch.float64)
            with torch.no_grad():
                lin.weight.copy_(torch.from_numpy(w))
                lin.bias.copy_(torch.from_numpy(b))
            self.layers.append(lin)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for lin in self.layers[:-1]:
            x = torch.tanh(lin(x))
        return self.layers[-1](x)


# --- MLX 版 --------------------------------------------------------------------


class MlxMLP(mnn.Module):
    def __init__(self, weights: list[tuple[np.ndarray, np.ndarray]]) -> None:
        super().__init__()
        self.layers = []
        for w, b in weights:
            lin = mnn.Linear(w.shape[1], w.shape[0])
            lin.weight = mx.array(w.astype(np.float32))
            lin.bias = mx.array(b.astype(np.float32))
            self.layers.append(lin)

    def __call__(self, x: mx.array) -> mx.array:
        for lin in self.layers[:-1]:
            x = mx.tanh(lin(x))
        return self.layers[-1](x)


def flat_torch(model: TorchMLP, attr: str) -> np.ndarray:
    """parameters() を自作 MLP と同じ順序(層ごとに W 行優先 → b)で 1 次元化する。"""
    parts = []
    for lin in model.layers:
        parts.append(getattr(lin.weight, attr).detach().numpy().ravel())
        parts.append(getattr(lin.bias, attr).detach().numpy().ravel())
    return np.concatenate(parts)


def flat_mlx(tree) -> np.ndarray:
    """MLX のパラメータ木(layers.i.weight / bias)を同じ順序で 1 次元化する。"""
    flat = dict(tree_flatten(tree))
    parts = []
    i = 0
    while f"layers.{i}.weight" in flat:
        parts.append(np.array(flat[f"layers.{i}.weight"], dtype=np.float64).ravel())
        parts.append(np.array(flat[f"layers.{i}.bias"], dtype=np.float64).ravel())
        i += 1
    return np.concatenate(parts)


def main() -> None:
    set_seed(SEED)
    rng = np.random.default_rng(SEED)
    x_np, y_np = make_data(rng)
    exp = ExperimentDir.create("phase01_compare")
    exp.save_config(
        {
            "n_samples": N_SAMPLES,
            "layers": LAYERS,
            "steps": STEPS,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "seed": SEED,
        }
    )

    # ---- 3 実装を同じ初期重みで用意 ----
    mine = MLP(2, LAYERS, nonlin="tanh", seed=SEED)
    weights = mine.export_weights()
    torch_model = TorchMLP(weights)
    mlx_model = MlxMLP(weights)
    print(
        f"MLP 2 -> {LAYERS}  ({len(mine.parameters())} params), {N_SAMPLES} samples, {STEPS} steps of AdamW"
    )

    x_list = x_np.tolist()
    y_list = y_np.tolist()
    x_t = torch.from_numpy(x_np)  # float64
    y_t = torch.from_numpy(y_np)
    x_m = mx.array(x_np.astype(np.float32))
    y_m = mx.array(y_np.astype(np.float32))

    # ---- 1) ステップ 0 の勾配比較 ----
    # 自作:forward → loss → backward で .grad が溜まる
    loss0 = mse([mine(x)[0] for x in x_list], y_list)
    mine.zero_grad()
    loss0.backward()
    g_mine = mine.flat_grads()

    # PyTorch:同じ作法
    torch_model.zero_grad()
    loss0_t = torch.mean((torch_model(x_t).squeeze(-1) - y_t) ** 2)
    loss0_t.backward()
    g_torch = flat_torch(torch_model, "grad")

    # MLX:損失関数を「モデルを引数に取る関数」として書き、value_and_grad で変換する
    def mlx_loss(model: MlxMLP, x: mx.array, y: mx.array) -> mx.array:
        return mx.mean((model(x).squeeze(-1) - y) ** 2)

    loss_and_grad = mnn.value_and_grad(mlx_model, mlx_loss)
    loss0_m, grads_m = loss_and_grad(mlx_model, x_m, y_m)
    mx.eval(loss0_m, grads_m)
    g_mlx = flat_mlx(grads_m)

    print("\n[ステップ 0]")
    print(f"  loss   mine={loss0.data:.8f}  torch={loss0_t.item():.8f}  mlx={loss0_m.item():.8f}")
    print(
        f"  max|grad_mine - grad_torch| = {np.max(np.abs(g_mine - g_torch)):.3e}   (両方 float64)"
    )
    print(
        f"  max|grad_mine - grad_mlx|   = {np.max(np.abs(g_mine - g_mlx)):.3e}   (MLX は float32)"
    )
    exp.log_metrics(
        0,
        loss_mine=loss0.data,
        loss_torch=loss0_t.item(),
        loss_mlx=loss0_m.item(),
        grad_diff_torch=float(np.max(np.abs(g_mine - g_torch))),
        grad_diff_mlx=float(np.max(np.abs(g_mine - g_mlx))),
    )

    # ---- 2) 200 ステップ学習して loss 曲線を比較 ----
    opt_mine = AdamW(mine.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    opt_torch = torch.optim.AdamW(torch_model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    try:
        opt_mlx = moptim.AdamW(learning_rate=LR, weight_decay=WEIGHT_DECAY, bias_correction=True)
    except TypeError:  # 古い MLX には bias_correction 引数がない
        opt_mlx = moptim.AdamW(learning_rate=LR, weight_decay=WEIGHT_DECAY)
        print("  注意: この MLX の AdamW はバイアス補正なし。序盤の曲線がずれる")

    hist = {"mine": [], "torch": [], "mlx": []}
    times = {"mine": 0.0, "torch": 0.0, "mlx": 0.0}
    for step in range(1, STEPS + 1):
        t0 = time.perf_counter()
        loss = mse([mine(x)[0] for x in x_list], y_list)
        mine.zero_grad()
        loss.backward()
        opt_mine.step()
        times["mine"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        opt_torch.zero_grad()
        loss_t = torch.mean((torch_model(x_t).squeeze(-1) - y_t) ** 2)
        loss_t.backward()
        opt_torch.step()
        times["torch"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        loss_m, grads_m = loss_and_grad(mlx_model, x_m, y_m)
        opt_mlx.update(mlx_model, grads_m)
        mx.eval(mlx_model.parameters(), opt_mlx.state, loss_m)
        times["mlx"] += time.perf_counter() - t0

        hist["mine"].append(loss.data)
        hist["torch"].append(loss_t.item())
        hist["mlx"].append(loss_m.item())
        exp.log_metrics(step, loss_mine=loss.data, loss_torch=loss_t.item(), loss_mlx=loss_m.item())
        if step % 50 == 0:
            print(
                f"  step {step:4d}  mine={loss.data:.6f}  torch={loss_t.item():.6f}  mlx={loss_m.item():.6f}"
            )

    p_mine, p_torch, p_mlx = (
        mine.flat_params(),
        flat_torch(torch_model, "data"),
        flat_mlx(mlx_model.parameters()),
    )
    print("\n[200 ステップ後]")
    print(f"  max|param_mine - param_torch| = {np.max(np.abs(p_mine - p_torch)):.3e}")
    print(f"  max|param_mine - param_mlx|   = {np.max(np.abs(p_mine - p_mlx)):.3e}")
    print(
        f"  所要時間  mine={times['mine']:.2f}s  torch={times['torch']:.2f}s  mlx={times['mlx']:.2f}s"
        "  (自作は Python のスカラー演算なので遅いのが正常)"
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, ls in (("mine", "-"), ("torch", "--"), ("mlx", ":")):
        ax.plot(range(1, STEPS + 1), hist[name], ls, label=name, linewidth=2)
    ax.set_xlabel("step")
    ax.set_ylabel("MSE loss")
    ax.set_yscale("log")
    ax.set_title("Same MLP / init / AdamW: mine vs torch vs mlx")  # 日本語フォントがないので英語
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(exp.path / "loss_compare.png", dpi=120)
    exp.append_notes(
        "# 3 実装の比較\n\n"
        f"- grad diff (step 0): torch {np.max(np.abs(g_mine - g_torch)):.3e}, mlx {np.max(np.abs(g_mine - g_mlx)):.3e}\n"
        f"- param diff (step {STEPS}): torch {np.max(np.abs(p_mine - p_torch)):.3e}, mlx {np.max(np.abs(p_mine - p_mlx)):.3e}\n"
        f"- final loss: mine {hist['mine'][-1]:.6f}, torch {hist['torch'][-1]:.6f}, mlx {hist['mlx'][-1]:.6f}\n"
        f"- time: mine {times['mine']:.2f}s, torch {times['torch']:.2f}s, mlx {times['mlx']:.2f}s"
    )
    print(f"\nSaved: {exp.path}")


if __name__ == "__main__":
    main()
