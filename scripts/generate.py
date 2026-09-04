"""学習済み checkpoint から生成する。

uv run python scripts/generate.py --run experiments/20260904_v0_1 --prompt "Once upon a time" --prompt "むかしむかし"
uv run python scripts/generate.py --run ... --checkpoint step_0001000 --temperature 1.0 --top-p 0.9
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.paths import DATA_DIR, PROJECT_ROOT, configure_caches  # noqa: E402

configure_caches()

import mlx.core as mx  # noqa: E402

from myllm.inference.generate import generate_tokens  # noqa: E402
from myllm.model.config import ModelConfig  # noqa: E402
from myllm.model.mlx_impl.model import MyLLM  # noqa: E402
from myllm.tokenizer.bpe import BPETokenizer  # noqa: E402
from myllm.tokenizer.special import ENDOFTEXT  # noqa: E402
from myllm.training.loop import Trainer  # noqa: E402
from myllm.utils.experiment import ExperimentDir  # noqa: E402


def load_model(run: Path, checkpoint: str | None) -> tuple[MyLLM, ModelConfig]:
    exp = ExperimentDir.open(run)
    cfg = ModelConfig(**exp.load_config()["model"])
    model = MyLLM(cfg)
    ckpt = exp.checkpoints_dir / checkpoint if checkpoint else Trainer.latest_checkpoint(exp)
    if ckpt is None or not ckpt.exists():
        raise FileNotFoundError(f"checkpoint がない: {ckpt}")
    weights = mx.load(str(ckpt / "model.safetensors"))
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    print(f"loaded {ckpt} ({cfg.n_params_str()})")
    return model, cfg


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", default=None, help="checkpoints/ 内のディレクトリ名。既定は latest"
    )
    parser.add_argument("--tokenizer", type=Path, default=DATA_DIR / "tokenizer" / "myllm-32k.json")
    parser.add_argument("--prompt", action="append", default=None)
    parser.add_argument("--max-tokens", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-cache", action="store_true", help="KV Cache を使わない(速度比較用)")
    args = parser.parse_args()

    model, _ = load_model(PROJECT_ROOT / args.run, args.checkpoint)
    tok = BPETokenizer.load(args.tokenizer)
    eot = tok.special_tokens[ENDOFTEXT]
    prompts = args.prompt or ["Once upon a time", "むかしむかし、"]
    for prompt in prompts:
        mx.random.seed(args.seed)
        ids = tok.encode(prompt)
        t0 = time.perf_counter()
        out = list(
            generate_tokens(
                model,
                ids,
                args.max_tokens,
                args.temperature,
                args.top_k,
                args.top_p,
                {eot},
                not args.no_cache,
            )
        )
        dt = time.perf_counter() - t0
        print(
            f"\n=== {prompt!r}  ({len(out)} tokens, {len(out) / dt:.1f} tok/s{', no cache' if args.no_cache else ''}) ==="
        )
        print(prompt + tok.decode(out))


if __name__ == "__main__":
    main()
