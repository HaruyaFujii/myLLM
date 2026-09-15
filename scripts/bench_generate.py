"""生成速度をバッチサイズごとに測る(Phase 10)。

GRPO は 1 ステップで G × プロンプト数の系列を生成するので、ここが全体の 9 割を占める。
バッチ化でどれだけ速くなるかを実測してから規模を決める。

uv run python scripts/bench_generate.py --run experiments/20260915_dpo_v1_0
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from myllm.utils.paths import DATA_DIR, PROJECT_ROOT, configure_caches  # noqa: E402

configure_caches()

import mlx.core as mx  # noqa: E402
from eval import load_model  # noqa: E402

from myllm.inference.kv_cache import make_caches  # noqa: E402
from myllm.inference.sampling_mlx import sample_next_token  # noqa: E402
from myllm.tokenizer.bpe import BPETokenizer  # noqa: E402


def bench(model, ids: list[int], batch: int, n_new: int) -> float:
    """トークン/秒(バッチ全体)。prefill は計測に含めない。"""
    caches = make_caches(len(model.blocks))
    x = mx.array([ids] * batch)
    mx.eval(model(x, caches=caches))  # ウォームアップ
    caches = make_caches(len(model.blocks))
    t0 = time.perf_counter()
    logits = model(x, caches=caches)[:, -1]
    for _ in range(n_new):
        nxt = sample_next_token(logits, 0.8, None, 0.9)
        mx.eval(nxt)
        logits = model(nxt[:, None], caches=caches)[:, -1]
    mx.eval(logits)
    return batch * n_new / (time.perf_counter() - t0)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8, 16, 32, 64])
    parser.add_argument("--n-new", type=int, default=128)
    parser.add_argument("--prompt", default="Question: What is 23 + 45?\nAnswer:")
    parser.add_argument("--tokenizer", type=Path, default=DATA_DIR / "tokenizer" / "myllm-32k.json")
    args = parser.parse_args()

    _, model, cfg, _ = load_model(PROJECT_ROOT / args.run, args.checkpoint)
    tok = BPETokenizer.load(args.tokenizer)
    ids = tok.encode(args.prompt)
    print(f"モデル {cfg.n_params_str()}、{args.n_new} トークン生成、プロンプト {len(ids)} トークン")
    base = None
    for b in args.batches:
        tps = bench(model, ids, b, args.n_new)
        base = base or tps
        print(f"  batch {b:>3}: {tps:8.0f} tok/s  ({tps / base:5.1f} 倍)")


if __name__ == "__main__":
    main()
