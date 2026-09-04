"""Phase 4:自作 Transformer(PyTorch 参照実装)を文字コーパスで学習し、GPT-2 型と Llama 型を比べる。
あわせて attention の重みをヒートマップに描く。

Phase 2 の MLPLM(文脈 8、val 1.93)と同じ英語コーパス・同じ文字語彙で、
「文脈のどこを見るかを学習で決める」Attention がどれだけ効くかを見る。

使い方:
    uv run python scripts/phase04_char_transformer.py                    # 両方式を 1000 ステップ
    uv run python scripts/phase04_char_transformer.py --styles llama --steps 3000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.paths import DATA_DIR, configure_caches  # noqa: E402

configure_caches()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from myllm.data.char_corpus import load_documents  # noqa: E402
from myllm.inference.sampling import sample_with_temperature  # noqa: E402
from myllm.model.config import ModelConfig  # noqa: E402
from myllm.model.torch_ref.model import MyLLM  # noqa: E402
from myllm.tokenizer.char import CharVocab  # noqa: E402
from myllm.training.losses import bits_per_token  # noqa: E402
from myllm.utils.device import torch_device  # noqa: E402
from myllm.utils.experiment import ExperimentDir  # noqa: E402
from myllm.utils.seed import set_seed  # noqa: E402

CHAR_DIR = DATA_DIR / "raw" / "char"


def load_split(lang: str) -> tuple[CharVocab, torch.Tensor, torch.Tensor]:
    langs = ("en", "ja") if lang == "both" else (lang,)
    train_parts, val_parts = [], []
    for _slug, _lang, doc in load_documents(CHAR_DIR, langs):
        cut = int(0.9 * len(doc))
        train_parts.append(doc[:cut])
        val_parts.append(doc[cut:])
    train_text, val_text = "\n\n".join(train_parts), "\n\n".join(val_parts)
    vocab = CharVocab.from_text(train_text + val_text)
    return vocab, torch.tensor(vocab.encode(train_text)), torch.tensor(vocab.encode(val_text))


def get_batch(
    ids: torch.Tensor, seq_len: int, batch: int, gen: torch.Generator, device
) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(0, len(ids) - seq_len - 1, (batch,), generator=gen)
    x = torch.stack([ids[s : s + seq_len] for s in starts])
    y = torch.stack([ids[s + 1 : s + seq_len + 1] for s in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def evaluate(
    model: MyLLM, ids: torch.Tensor, seq_len: int, device, n_batches: int = 20, batch: int = 64
) -> float:
    gen = torch.Generator().manual_seed(1234)  # 評価は毎回同じ窓で
    model.eval()
    total = 0.0
    for _ in range(n_batches):
        x, y = get_batch(ids, seq_len, batch, gen, device)
        _, loss = model(x, targets=y)
        total += loss.item()
    model.train()
    return total / n_batches


@torch.no_grad()
def generate(
    model: MyLLM, vocab: CharVocab, n_chars: int, temperature: float, device, seq_len: int
) -> str:
    model.eval()
    ctx = torch.tensor([[vocab.stoi.get("\n", 0)]], device=device)
    gen = torch.Generator().manual_seed(0)
    for _ in range(n_chars):
        logits, _ = model(ctx[:, -seq_len:])
        nxt = sample_with_temperature(logits[0, -1].float().cpu(), temperature, gen)
        ctx = torch.cat([ctx, nxt.view(1, 1).to(device)], dim=1)
    model.train()
    return vocab.decode(ctx[0, 1:].tolist())


def attention_heatmaps(model: MyLLM, vocab: CharVocab, text: str, device, out: Path) -> None:
    """各層の先頭ヘッドの attention 重みを描く。"""
    ids = torch.tensor([vocab.encode(text)], device=device)
    model.eval()
    with torch.no_grad():
        x = model.embed(ids)
        maps = []
        for block in model.blocks:
            _, w = block.attn(block.attn_norm(x), return_weights=True)
            maps.append(w[0].float().cpu())  # (H, T, T)
            x = block(x)
    n_layers, n_heads = len(maps), maps[0].shape[0]
    fig, axes = plt.subplots(n_layers, n_heads, figsize=(3 * n_heads, 3 * n_layers), squeeze=False)
    labels = [c if c != "\n" else "\\n" for c in text]
    for li, w in enumerate(maps):
        for hi in range(n_heads):
            ax = axes[li][hi]
            ax.imshow(w[hi], cmap="Blues", vmin=0, vmax=1)
            ax.set_title(f"L{li} H{hi}", fontsize=9)
            ax.set_xticks(range(len(text)))
            ax.set_yticks(range(len(text)))
            ax.set_xticklabels(labels, fontsize=6, family="monospace")
            ax.set_yticklabels(labels, fontsize=6, family="monospace")
    fig.suptitle("attention weights (rows = query position, cols = key position)")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--lang", choices=["en", "ja", "both"], default="en")
    parser.add_argument("--styles", default="gpt2,llama")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--rope-theta", type=float, default=10000.0)
    parser.add_argument(
        "--eval-seq-len", type=int, default=None, help="学習長より長い系列で評価(RoPE の外挿実験)"
    )
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default="phase04_char_transformer")
    args = parser.parse_args()
    device = torch_device()
    set_seed(args.seed)

    vocab, train_ids, val_ids = load_split(args.lang)
    print(
        f"lang={args.lang} vocab={vocab.vocab_size} train={len(train_ids):,} val={len(val_ids):,} device={device}"
    )
    exp = ExperimentDir.create(args.name)
    exp.save_config(vars(args) | {"vocab_size": vocab.vocab_size})

    results = {}
    for style in args.styles.split(","):
        make = ModelConfig.gpt2_style if style == "gpt2" else ModelConfig.llama_style
        cfg = make(
            vocab_size=vocab.vocab_size,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            n_kv_heads=args.n_heads if style == "gpt2" else max(1, args.n_heads // 2),
            max_seq_len=max(args.seq_len, args.eval_seq_len or 0),
            rope_theta=args.rope_theta,
            name=style,
        )
        set_seed(args.seed)
        model = MyLLM(cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
        gen = torch.Generator().manual_seed(args.seed)
        print(
            f"\n=== {style}: {cfg.n_params_str()} params  d_ff={cfg.d_ff} kv_heads={cfg.n_kv_heads} ==="
        )
        t0 = time.perf_counter()
        for step in range(1, args.steps + 1):
            x, y = get_batch(train_ids, args.seq_len, args.batch, gen, device)
            _, loss = model(x, targets=y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 50 == 0:
                exp.log_metrics(step, **{f"{style}/train_loss": loss.item()})
            if step % args.eval_every == 0 or step == args.steps:
                val = evaluate(model, val_ids, args.seq_len, device)
                exp.log_metrics(step, **{f"{style}/val_loss": val})
                print(
                    f"  step {step:5d}  train {loss.item():.4f}  val {val:.4f} ({bits_per_token(val):.3f} bits/char)  {time.perf_counter() - t0:.0f}s"
                )
        results[style] = (cfg.n_params(), val)
        if args.eval_seq_len and args.eval_seq_len != args.seq_len:
            val_long = evaluate(model, val_ids, args.eval_seq_len, device)
            exp.log_metrics(args.steps, **{f"{style}/val_loss_len{args.eval_seq_len}": val_long})
            print(
                f"  外挿: 学習長 {args.seq_len} → 評価長 {args.eval_seq_len}: val {val_long:.4f} (学習長では {val:.4f})"
            )
        sample = generate(model, vocab, 300, 0.8, device, args.seq_len)
        (exp.path / f"sample_{style}.txt").write_text(sample, encoding="utf-8")
        print(f"  --- 生成(T=0.8) ---\n{sample[:300]}\n  ---")
        probe = (
            "First Citizen:\nBefore we proceed"
            if args.lang != "ja"
            else "吾輩は猫である。名前はまだ無い。"
        )
        attention_heatmaps(
            model, vocab, probe[: args.seq_len], device, exp.path / f"attention_{style}.png"
        )

    print(f"\n{'style':<8} {'params':>10} {'val loss':>9} {'bits/char':>10}")
    for style, (n, val) in results.items():
        print(f"{style:<8} {n:>10,} {val:>9.4f} {bits_per_token(val):>10.3f}")
    exp.append_notes(
        "# 結果\n\n"
        + "\n".join(f"- {s}: params {n:,}, val {v:.4f}" for s, (n, v) in results.items())
    )
    print(f"\nSaved: {exp.path}")


if __name__ == "__main__":
    main()
