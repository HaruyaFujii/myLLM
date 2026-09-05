"""方策(v1.0-Chat)から選好ラベル用のサンプルを生成する(Phase 9)。

uv run python scripts/phase09_sample.py --run experiments/<日付>_sft_v1_0 --prompts data/processed/preference/prompts.jsonl --out data/processed/preference/samples.jsonl --n 4

prompts.jsonl の各行:{"id": "...", "messages": [{"role": "user", "content": "..."}, ...]}
(SFT データをそのまま渡してよい。末尾の assistant 発話は捨てて、最後の user 発話までをプロンプトにする)
出力の各行:{"id", "messages", "responses": [n 個]}。既にある id は飛ばすので中断・再開できる。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from myllm.utils.paths import DATA_DIR, PROJECT_ROOT, configure_caches  # noqa: E402

configure_caches()

from eval import load_model  # noqa: E402  scripts/eval.py の関数を再利用

from myllm.posttrain.sample import DEFAULT_TEMPERATURE, DEFAULT_TOP_P, sample_to_jsonl  # noqa: E402
from myllm.posttrain.sft_dataset import iter_jsonl  # noqa: E402
from myllm.tokenizer.bpe import BPETokenizer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=4, help="プロンプトごとの応答数")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None, help="先頭からこの件数だけ")
    parser.add_argument("--tokenizer", type=Path, default=DATA_DIR / "tokenizer" / "myllm-32k.json")
    args = parser.parse_args()

    exp, model, model_cfg, ckpt = load_model(PROJECT_ROOT / args.run, args.checkpoint)
    tok = BPETokenizer.load(args.tokenizer)
    print(f"model: {exp.path.name} {model_cfg.n_params_str()}  checkpoint: {ckpt.name}")
    n_new = sample_to_jsonl(
        model,
        tok,
        iter_jsonl([args.prompts]),
        args.out,
        args.n,
        args.max_new_tokens,
        args.temperature,
        args.top_p,
        args.seed,
        args.limit,
    )
    print(f"{n_new} prompts × {args.n} responses → {args.out}")


if __name__ == "__main__":
    main()
