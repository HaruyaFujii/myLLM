"""ハードウェア実測ベンチマーク(Phase 0)。

M1 Max 上で PyTorch(MPS)と MLX について
  1. 行列積の実効 TFLOPS
  2. メモリコピー帯域(GB/s)
  3. 小さな Transformer の学習スループット(tok/s)と使用メモリ
を測り、experiments/<日付>_bench/metrics.jsonl に保存する。

PyTorch と MLX は互いの GPU メモリ確保状況に影響される(同一プロセスで続けて測ると
帯域が 1/7 になる事例を確認)ため、フレームワークごとに別プロセスで実行して結果を合算する。

注意:ここで使う Transformer は各フレームワーク付属の部品(nn.TransformerEncoder 等)を
組み合わせた「ベンチ専用モデル」である。MyLLM 本体の Attention は Phase 4 で自作する。

使い方:
    uv run python scripts/bench_hardware.py            # フルサイズ
    uv run python scripts/bench_hardware.py --quick    # 小さめ(動作確認用)
    uv run python scripts/bench_hardware.py --skip-torch / --skip-mlx
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

# scripts/ 直下から実行しても myllm を import できるようにする
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.device import hardware_info, mlx_gpu_available, mps_available  # noqa: E402
from myllm.utils.experiment import ExperimentDir  # noqa: E402
from myllm.utils.seed import set_seed  # noqa: E402


@dataclass(frozen=True)
class BenchConfig:
    """ベンチマークの規模。--quick で小さくする。"""

    matmul_n: int = 4096
    matmul_iters: int = 20
    copy_bytes: int = 1 << 30  # 1 GiB
    copy_iters: int = 10
    vocab_size: int = 32_000
    d_model: int = 512
    n_layers: int = 4
    n_heads: int = 8
    seq_len: int = 512
    batch_size: int = 16
    train_steps: int = 20
    warmup_steps: int = 3
    learning_rate: float = 1e-4


QUICK = BenchConfig(
    matmul_n=2048,
    matmul_iters=10,
    copy_bytes=1 << 28,
    copy_iters=5,
    vocab_size=8_000,
    d_model=256,
    n_layers=2,
    seq_len=256,
    batch_size=8,
    train_steps=10,
    warmup_steps=2,
)


def _tflops(n: int, iters: int, seconds: float) -> float:
    """n×n 行列積 iters 回の実効 TFLOPS。行列積 1 回は 2n^3 FLOP。"""
    return 2 * n**3 * iters / seconds / 1e12


def _gbps(nbytes: int, iters: int, seconds: float) -> float:
    """コピー帯域。読み + 書きで 2 倍のバイトが動く。"""
    return 2 * nbytes * iters / seconds / 1e9


# ---------------------------------------------------------------------------
# PyTorch(MPS)
# ---------------------------------------------------------------------------


def bench_torch_matmul(cfg: BenchConfig, dtype_name: str) -> float:
    import torch

    dev = torch.device("mps")
    dtype = getattr(torch, dtype_name)
    a = torch.randn(cfg.matmul_n, cfg.matmul_n, device=dev, dtype=dtype)
    b = torch.randn(cfg.matmul_n, cfg.matmul_n, device=dev, dtype=dtype)
    for _ in range(3):
        _ = a @ b
    torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(cfg.matmul_iters):
        _ = a @ b
    torch.mps.synchronize()
    return _tflops(cfg.matmul_n, cfg.matmul_iters, time.perf_counter() - t0)


def bench_torch_copy(cfg: BenchConfig) -> float:
    import torch

    dev = torch.device("mps")
    x = torch.ones(cfg.copy_bytes // 4, device=dev, dtype=torch.float32)
    _ = x.clone()
    torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(cfg.copy_iters):
        _ = x.clone()
    torch.mps.synchronize()
    return _gbps(cfg.copy_bytes, cfg.copy_iters, time.perf_counter() - t0)


def bench_torch_train(cfg: BenchConfig) -> dict[str, float]:
    """ベンチ専用の小さな decoder-only LM を fp32 で学習し tok/s を測る。"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    dev = torch.device("mps")

    class BenchLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
            self.pos_emb = nn.Embedding(cfg.seq_len, cfg.d_model)
            layer = nn.TransformerEncoderLayer(
                d_model=cfg.d_model,
                nhead=cfg.n_heads,
                dim_feedforward=4 * cfg.d_model,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.blocks = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(cfg.d_model)
            self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            _, t = ids.shape
            x = self.tok_emb(ids) + self.pos_emb(torch.arange(t, device=ids.device))
            mask = nn.Transformer.generate_square_subsequent_mask(t, device=ids.device)
            return self.head(self.norm(self.blocks(x, mask=mask)))

    model = BenchLM().to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    ids = torch.randint(0, cfg.vocab_size, (cfg.batch_size, cfg.seq_len), device=dev)
    targets = torch.roll(ids, shifts=-1, dims=1)

    def step() -> None:
        logits = model(ids)
        loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), targets.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    for _ in range(cfg.warmup_steps):
        step()
    torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(cfg.train_steps):
        step()
    torch.mps.synchronize()
    dt = time.perf_counter() - t0
    tokens = cfg.batch_size * cfg.seq_len * cfg.train_steps
    return {
        "torch_train_fp32_tok_per_s": tokens / dt,
        "torch_train_step_ms": dt / cfg.train_steps * 1e3,
        "torch_train_peak_mem_gb": torch.mps.driver_allocated_memory() / 1024**3,
        "bench_model_params_m": n_params / 1e6,
    }


# ---------------------------------------------------------------------------
# MLX
# ---------------------------------------------------------------------------


def bench_mlx_matmul(cfg: BenchConfig, dtype_name: str) -> float:
    import mlx.core as mx

    dtype = getattr(mx, dtype_name)
    a = mx.random.normal((cfg.matmul_n, cfg.matmul_n)).astype(dtype)
    b = mx.random.normal((cfg.matmul_n, cfg.matmul_n)).astype(dtype)
    mx.eval(a, b)
    for _ in range(3):
        mx.eval(a @ b)
    t0 = time.perf_counter()
    for _ in range(cfg.matmul_iters):
        # MLX は遅延評価なので、毎回 eval して実際に計算させる
        mx.eval(a @ b)
    return _tflops(cfg.matmul_n, cfg.matmul_iters, time.perf_counter() - t0)


def bench_mlx_copy(cfg: BenchConfig) -> float:
    import mlx.core as mx

    x = mx.ones((cfg.copy_bytes // 4,), dtype=mx.float32)
    mx.eval(x)
    mx.eval(x + 1.0)
    t0 = time.perf_counter()
    for _ in range(cfg.copy_iters):
        # 読み 1 回 + 書き 1 回を強制する(単なる参照コピーにならないよう演算を挟む)
        mx.eval(x + 1.0)
    return _gbps(cfg.copy_bytes, cfg.copy_iters, time.perf_counter() - t0)


def bench_mlx_train(cfg: BenchConfig, dtype_name: str) -> dict[str, float]:
    """ベンチ専用の小さな decoder-only LM を MLX で学習し tok/s を測る。"""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    dtype = getattr(mx, dtype_name)

    class BenchLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
            self.pos_emb = nn.Embedding(cfg.seq_len, cfg.d_model)
            self.blocks = nn.TransformerEncoder(
                num_layers=cfg.n_layers,
                dims=cfg.d_model,
                num_heads=cfg.n_heads,
                mlp_dims=4 * cfg.d_model,
                dropout=0.0,
                activation=nn.gelu,
                norm_first=True,
            )
            self.norm = nn.LayerNorm(cfg.d_model)
            self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        def __call__(self, ids: mx.array) -> mx.array:
            _, t = ids.shape
            x = self.tok_emb(ids) + self.pos_emb(mx.arange(t))
            mask = nn.MultiHeadAttention.create_additive_causal_mask(t).astype(x.dtype)
            return self.head(self.norm(self.blocks(x, mask)))

    model = BenchLM()
    if dtype != mx.float32:
        model.set_dtype(dtype)
    mx.eval(model.parameters())
    n_params = sum(p.size for _, p in tree_flatten(model.parameters()))
    opt = optim.AdamW(learning_rate=cfg.learning_rate)
    ids = mx.random.randint(0, cfg.vocab_size, (cfg.batch_size, cfg.seq_len))
    targets = mx.roll(ids, shift=-1, axis=1)

    def loss_fn(m: nn.Module, x: mx.array, y: mx.array) -> mx.array:
        logits = m(x).reshape(-1, cfg.vocab_size)
        return nn.losses.cross_entropy(logits, y.reshape(-1), reduction="mean")

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    def step() -> None:
        loss, grads = loss_and_grad(model, ids, targets)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)

    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    for _ in range(cfg.warmup_steps):
        step()
    t0 = time.perf_counter()
    for _ in range(cfg.train_steps):
        step()
    dt = time.perf_counter() - t0
    tokens = cfg.batch_size * cfg.seq_len * cfg.train_steps
    peak = mx.get_peak_memory() if hasattr(mx, "get_peak_memory") else 0
    tag = f"mlx_train_{dtype_name}"
    return {
        f"{tag}_tok_per_s": tokens / dt,
        f"{tag}_step_ms": dt / cfg.train_steps * 1e3,
        f"{tag}_peak_mem_gb": peak / 1024**3,
        "bench_model_params_m": n_params / 1e6,
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

FRAMEWORKS = ("torch", "mlx")


def _run(label: str, fn, results: dict[str, float | str]) -> None:
    """1 項目を実行して結果を表示・蓄積する。失敗しても他の項目は続ける。"""
    print(f"  {label:<36}", end="", flush=True)
    t0 = time.perf_counter()
    try:
        out = fn()
    except Exception as e:  # noqa: BLE001 — ベンチは 1 項目の失敗で全体を止めない
        print(f"FAILED: {type(e).__name__}: {e}")
        results[f"{label}_error"] = f"{type(e).__name__}: {e}"
        return
    if isinstance(out, dict):
        results.update(out)
        main_key = next(k for k in out if k.endswith("tok_per_s"))
        print(f"{out[main_key]:>12,.0f} tok/s   ({time.perf_counter() - t0:.1f}s)")
    else:
        results[label] = out
        unit = "TFLOPS" if "matmul" in label else "GB/s"
        print(f"{out:>12.2f} {unit}   ({time.perf_counter() - t0:.1f}s)")


def run_framework(framework: str, cfg: BenchConfig) -> dict[str, float | str]:
    """1 つのフレームワークの全項目を(このプロセス内で)実行する。"""
    results: dict[str, float | str] = {}
    if framework == "torch":
        if not mps_available():
            print("\n[PyTorch] MPS が使えないためスキップ")
            return results
        print("\n[PyTorch / MPS]")
        _run("torch_matmul_fp32_tflops", lambda: bench_torch_matmul(cfg, "float32"), results)
        _run("torch_matmul_fp16_tflops", lambda: bench_torch_matmul(cfg, "float16"), results)
        _run("torch_copy_gbps", lambda: bench_torch_copy(cfg), results)
        _run("torch_train_fp32", lambda: bench_torch_train(cfg), results)
    elif framework == "mlx":
        if not mlx_gpu_available():
            print("\n[MLX] GPU が既定デバイスでないためスキップ")
            return results
        print("\n[MLX / GPU]")
        _run("mlx_matmul_fp32_tflops", lambda: bench_mlx_matmul(cfg, "float32"), results)
        _run("mlx_matmul_bf16_tflops", lambda: bench_mlx_matmul(cfg, "bfloat16"), results)
        _run("mlx_copy_gbps", lambda: bench_mlx_copy(cfg), results)
        _run("mlx_train_fp32", lambda: bench_mlx_train(cfg, "float32"), results)
        _run("mlx_train_bf16", lambda: bench_mlx_train(cfg, "bfloat16"), results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--quick", action="store_true", help="小さい設定で動作確認")
    parser.add_argument("--skip-torch", action="store_true")
    parser.add_argument("--skip-mlx", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    # 以下は親プロセスが子プロセスを起動するときに使う内部オプション
    parser.add_argument("--framework", choices=FRAMEWORKS, help=argparse.SUPPRESS)
    parser.add_argument("--json-out", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    cfg = QUICK if args.quick else BenchConfig()
    set_seed(args.seed)

    # --- 子プロセス:1 フレームワーク分を測って JSON に書くだけ ---
    if args.framework:
        results = run_framework(args.framework, cfg)
        if args.json_out:
            args.json_out.write_text(json.dumps(results, ensure_ascii=False))
        return

    # --- 親プロセス:フレームワークごとに子プロセスを起動し、結果を合算して保存 ---
    hw = hardware_info()
    print(f"Hardware: {hw.chip} / {hw.total_memory_gb} GB / {hw.cpu_count} CPU / {hw.platform}")
    print(f"Config:   {cfg}", flush=True)  # 子プロセスの出力より先に出すため flush

    selected = [
        fw
        for fw in FRAMEWORKS
        if not (fw == "torch" and args.skip_torch) and not (fw == "mlx" and args.skip_mlx)
    ]
    results: dict[str, float | str] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for fw in selected:
            out = Path(tmp) / f"{fw}.json"
            cmd = [
                sys.executable,
                __file__,
                "--framework",
                fw,
                "--json-out",
                str(out),
                "--seed",
                str(args.seed),
            ]
            if args.quick:
                cmd.append("--quick")
            proc = subprocess.run(cmd, check=False)  # 子の標準出力はそのまま表示される
            if out.exists():
                results.update(json.loads(out.read_text()))
            else:
                results[f"{fw}_error"] = f"child process exited with code {proc.returncode}"

    exp = ExperimentDir.create("bench_quick" if args.quick else "bench")
    exp.save_config({"bench": cfg, "hardware": hw, "seed": args.seed, "frameworks": selected})
    exp.log_metrics(0, **results)
    exp.append_notes(
        "# ハードウェア実測\n\n"
        f"- {hw.chip}, {hw.total_memory_gb} GB\n"
        f"- 設定: {'quick' if args.quick else 'full'}、フレームワークごとに別プロセスで実行\n"
        "- 結果は metrics.jsonl を参照。考察は notes/phase00_env.md に書く。"
    )
    print(f"\nSaved: {exp.metrics_path}")


if __name__ == "__main__":
    main()
