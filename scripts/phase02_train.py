"""Phase 2:文字レベル言語モデルの学習と生成。

BigramCount(数えるだけ)→ BigramNN(1 層 NN)→ MLPLM(文脈 k 文字)の順に学習し、
val loss、bits/char、生成サンプルを比較する。

使い方:
    uv run python scripts/phase02_train.py                       # 日英混在、3 モデル
    uv run python scripts/phase02_train.py --lang en --model mlp --context 16
    uv run python scripts/phase02_train.py --lang ja --temperatures 0.5,1.0,1.5
    uv run python scripts/phase02_train.py --lang en --model mlp --emb 2 --plot-embedding
"""

from __future__ import annotations

import argparse
import math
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
from myllm.model.torch_ref.charlm import MLPLM, BigramCount, BigramNN, n_params  # noqa: E402
from myllm.tokenizer.char import CharVocab  # noqa: E402
from myllm.training.losses import bits_per_token, cross_entropy  # noqa: E402
from myllm.utils.device import torch_device  # noqa: E402
from myllm.utils.experiment import ExperimentDir  # noqa: E402
from myllm.utils.seed import set_seed  # noqa: E402

CHAR_DIR = DATA_DIR / "raw" / "char"


def make_windows(ids: torch.Tensor, context: int) -> tuple[torch.Tensor, torch.Tensor]:
    """連続したトークン列から (文脈 k 文字, 次の 1 文字) の全組を作る。

    unfold で長さ k+1 の窓を 1 文字ずつずらして切り出す → 先頭 k 個が入力、最後の 1 個が正解。
    """
    windows = ids.unfold(0, context + 1, 1)  # (N, k+1)
    return windows[:, :-1], windows[:, -1]


@torch.no_grad()
def evaluate(model, x: torch.Tensor, y: torch.Tensor, batch: int = 8192) -> float:
    """全窓を順に流して平均 cross-entropy を返す(評価は乱数に依存させない)。"""
    total, count = 0.0, 0
    for i in range(0, len(x), batch):
        logits = model(x[i : i + batch])
        total += cross_entropy(logits, y[i : i + batch]).item() * len(logits)
        count += len(logits)
    return total / count


def train_nn(
    model: torch.nn.Module,
    name: str,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    args: argparse.Namespace,
    exp: ExperimentDir,
    gen: torch.Generator,
) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """ミニバッチ学習。train loss は 50 ステップごと、val loss は eval_every ごとに記録。"""
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    train_hist: list[tuple[int, float]] = []
    val_hist: list[tuple[int, float]] = []
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, len(train_x), (args.batch,), generator=gen)
        logits = model(train_x[idx].to(args.device))
        loss = cross_entropy(logits, train_y[idx].to(args.device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step % 50 == 0 or step == 1:
            train_hist.append((step, loss.item()))
            exp.log_metrics(step, **{f"{name}/train_loss": loss.item()})
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            val_loss = evaluate(model, val_x, val_y)
            model.train()
            val_hist.append((step, val_loss))
            exp.log_metrics(step, **{f"{name}/val_loss": val_loss})
            print(
                f"  [{name}] step {step:5d}  train {loss.item():.4f}  val {val_loss:.4f}"
                f"  ({bits_per_token(val_loss):.3f} bits/char)  {time.perf_counter() - t0:.1f}s"
            )
    return train_hist, val_hist


@torch.no_grad()
def generate(
    model,
    vocab: CharVocab,
    context: int,
    n_chars: int,
    temperature: float,
    gen: torch.Generator,
    device,
) -> str:
    """改行を文脈の初期値にして n_chars 文字を生成する。"""
    start = vocab.stoi.get("\n", 0)
    ctx = torch.full((1, context), start, dtype=torch.long, device=device)
    out: list[int] = []
    for _ in range(n_chars):
        logits = model(ctx[:, -context:])
        nxt = sample_with_temperature(logits.float().cpu(), temperature, gen)
        out.append(int(nxt))
        ctx = torch.cat([ctx, nxt.view(1, 1).to(device)], dim=1)
    return vocab.decode(out)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", choices=["bigram", "bigram_nn", "mlp", "all"], default="all")
    parser.add_argument("--lang", choices=["en", "ja", "both"], default="both")
    parser.add_argument("--context", type=int, default=8, help="MLPLM の文脈長(文字数)")
    parser.add_argument("--emb", type=int, default=24)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--temperatures", default="0.8", help="カンマ区切り。例 0.5,1.0,1.5")
    parser.add_argument(
        "--plot-embedding", action="store_true", help="MLP の emb が 2 次元のとき散布図を描く"
    )
    parser.add_argument("--gen-chars", type=int, default=300)
    parser.add_argument("--device", default="auto", help="auto | cpu | mps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()
    args.device = torch_device() if args.device == "auto" else torch.device(args.device)
    set_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)

    # ---- データ:文書ごとに 90/10 に分けてから連結 → 文字語彙 → ID 列 ----
    # 連結後に末尾 10% を切ると、最後の文書(日英混在なら日本語)だけが val になってしまう。
    langs = ("en", "ja") if args.lang == "both" else (args.lang,)
    docs = load_documents(CHAR_DIR, langs)
    train_parts, val_parts = [], []
    for _slug, _lang, doc in docs:
        cut = int(0.9 * len(doc))
        train_parts.append(doc[:cut])
        val_parts.append(doc[cut:])
    train_text, val_text = "\n\n".join(train_parts), "\n\n".join(val_parts)
    vocab = CharVocab.from_text(train_text + val_text)
    train_ids = torch.tensor(vocab.encode(train_text), dtype=torch.long)
    val_ids = torch.tensor(vocab.encode(val_text), dtype=torch.long)
    ids = torch.cat([train_ids, val_ids])
    print(f"documents: {[s for s, _, _ in docs]}")
    ln_v = math.log(vocab.vocab_size)
    print(
        f"lang={args.lang}  chars={len(ids):,}  vocab={vocab.vocab_size}  ln(V)={ln_v:.3f} nats = {bits_per_token(ln_v):.3f} bits"
    )
    print(f"device={args.device}")

    exp = ExperimentDir.create(args.name or f"phase02_{args.lang}")
    exp.save_config(
        {k: (str(v) if k == "device" else v) for k, v in vars(args).items()}
        | {"n_chars": len(ids), "vocab_size": vocab.vocab_size, "ln_v": ln_v}
    )
    vocab.save(exp.path / "vocab.json")
    (exp.path / "samples").mkdir(exist_ok=True)

    models = ["bigram", "bigram_nn", "mlp"] if args.model == "all" else [args.model]
    summary: list[tuple[str, int, float, float]] = []
    curves: dict[str, tuple[list, list]] = {}

    for name in models:
        print(f"\n=== {name} ===")
        if name == "bigram":
            # 学習なし。カウント → log 確率。CPU の float64 で数える(MPS は float64 非対応)
            model = BigramCount(vocab.vocab_size)
            model.fit(train_ids)
            tx, ty = make_windows(train_ids, 1)
            vx, vy = make_windows(val_ids, 1)
            tr, va = evaluate(model, tx, ty), evaluate(model, vx, vy)
            n_p = vocab.vocab_size**2
            device = torch.device("cpu")
            print(f"  train {tr:.4f}  val {va:.4f}  ({bits_per_token(va):.3f} bits/char)")
        else:
            context = 1 if name == "bigram_nn" else args.context
            model = (
                BigramNN(vocab.vocab_size)
                if name == "bigram_nn"
                else MLPLM(vocab.vocab_size, context, args.emb, args.hidden)
            ).to(args.device)
            device = args.device
            tx, ty = make_windows(train_ids, context)
            vx, vy = (t.to(args.device) for t in make_windows(val_ids, context))
            train_hist, val_hist = train_nn(model, name, tx, ty, vx, vy, args, exp, gen)
            curves[name] = (train_hist, val_hist)
            model.eval()
            tr, va = train_hist[-1][1], val_hist[-1][1]
            n_p = n_params(model)

        for temp in (float(x) for x in args.temperatures.split(",")):
            sample = generate(
                model, vocab, getattr(model, "context_size", 1), args.gen_chars, temp, gen, device
            )
            (exp.path / "samples" / f"{name}_T{temp:g}.txt").write_text(sample, encoding="utf-8")
            print(f"  --- 生成(T={temp:g}) ---\n{sample[:300]}\n  ---")
        summary.append((name, n_p, tr, va))

        if name == "mlp" and args.plot_embedding and args.emb == 2:
            emb = model.embedding.weight.detach().cpu().numpy()
            fig, ax = plt.subplots(figsize=(8, 8))
            ax.scatter(emb[:, 0], emb[:, 1], s=4, alpha=0.4)
            # 英字・数字・記号だけラベルを描く(日本語は数が多すぎて読めない)
            for i, ch in enumerate(vocab.itos):
                if ch.isascii() and ch.isprintable() and ch != " ":
                    ax.annotate(ch, (emb[i, 0], emb[i, 1]), fontsize=9)
            ax.set_title("2-D character embeddings (ASCII labeled)")
            fig.tight_layout()
            fig.savefig(exp.path / "embedding_2d.png", dpi=120)

    # ---- まとめ ----
    print(
        f"\n{'model':<10} {'params':>10} {'train':>8} {'val':>8} {'bits/char':>10}   (一様分布 = {ln_v:.3f} nats)"
    )
    lines = []
    for name, n_p, tr, va in summary:
        line = f"{name:<10} {n_p:>10,} {tr:>8.4f} {va:>8.4f} {bits_per_token(va):>10.3f}"
        print(line)
        lines.append(line)
    exp.append_notes("# 結果\n\n```\n" + "\n".join(lines) + "\n```")

    if curves:
        fig, ax = plt.subplots(figsize=(6, 4))
        for name, (tr_h, va_h) in curves.items():
            ax.plot(*zip(*tr_h, strict=True), label=f"{name} train", alpha=0.6)
            ax.plot(*zip(*va_h, strict=True), "o-", label=f"{name} val")
        ax.axhline(ln_v, color="gray", ls=":", label="uniform ln(V)")
        ax.set_xlabel("step")
        ax.set_ylabel("cross-entropy (nats)")
        ax.set_title(f"char LM / lang={args.lang} / V={vocab.vocab_size}")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(exp.path / "loss.png", dpi=120)
    print(f"\nSaved: {exp.path}")


if __name__ == "__main__":
    main()
