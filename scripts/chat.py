"""対話 CLI(Phase 8)。SFT 済み checkpoint と会話する。

uv run python scripts/chat.py --run experiments/<日付>_sft_v1_0
uv run python scripts/chat.py --run ... --system "あなたは MyLLM です。" --temperature 0.5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.paths import DATA_DIR, PROJECT_ROOT, configure_caches  # noqa: E402

configure_caches()

from generate import load_model  # noqa: E402  scripts/generate.py の関数を再利用

from myllm.inference.chat import chat_reply  # noqa: E402
from myllm.tokenizer.bpe import BPETokenizer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--tokenizer", type=Path, default=DATA_DIR / "tokenizer" / "myllm-32k.json")
    parser.add_argument("--system", default=None)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    args = parser.parse_args()

    model, _ = load_model(PROJECT_ROOT / args.run, args.checkpoint)
    tok = BPETokenizer.load(args.tokenizer)
    messages = [{"role": "system", "content": args.system}] if args.system else []
    print("(空行で終了。/reset で履歴を消す)")
    while True:
        try:
            user = input("\nuser> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user:
            break
        if user == "/reset":
            messages = messages[:1] if args.system else []
            continue
        messages.append({"role": "user", "content": user})
        reply = chat_reply(model, tok, messages, args.max_tokens, args.temperature, args.top_p)
        messages.append({"role": "assistant", "content": reply})
        print(f"assistant> {reply}")


if __name__ == "__main__":
    main()
