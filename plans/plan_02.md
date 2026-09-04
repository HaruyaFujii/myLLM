# Phase 02 — 文字レベル言語モデル

## 目的

「LLM の本質は次トークン予測」を、文字単位の小さなモデルで体験する。bigram → MLP 言語モデルを PyTorch で作り、自作 softmax / cross-entropy とサンプリングで文章を生成する。

## なぜ今これをやるか

Transformer に行く前に、Embedding → モデル → Softmax → 次トークン確率、という LM の骨格を最小構成で固める。日英混在コーパスを使い、文字種の多い日本語で語彙サイズがどう効くかも先に見ておく。

## 理論キーワードと読むもの

- 言語モデル = 条件付き確率 P(x_t | x_<t) の積。
- bigram、n-gram、Bengio et al. 2003「A Neural Probabilistic Language Model」。
- softmax、log-sum-exp による数値安定化、cross-entropy と negative log-likelihood、perplexity、bits per character。
- 一様分布のときの loss = ln(V) が「何も学んでいない」基準になる。
- サンプリング:greedy、temperature、top-k。
- 読むもの:Karpathy「makemore」シリーズ、Bengio 2003 §3。

## 実装タスク

- [x] `scripts/phase02_data.py`:TinyShakespeare と青空文庫(パブリックドメイン作品を 2〜3 本)を `data/raw/char/` にダウンロードし、文字語彙を作る。出典を `data/README.md` に記録。
- [x] `myllm/model/torch_ref/charlm.py`:`BigramCount`(頻度表)、`BigramNN`(Embedding が直接 logits)、`MLPLM`(文脈 8 文字、Embedding → concat → hidden → logits)。
- [x] `myllm/training/losses.py`:`softmax`、`log_softmax`、`cross_entropy` を自作し、`torch.nn.functional` と一致確認。
- [x] `myllm/inference/sampling.py`:`greedy`、`sample_with_temperature`、`top_k`(Phase 5 で top-p を追加)。
- [x] `scripts/phase02_train.py`:3 モデルを順に学習、val loss と bits/char を記録、各モデルで 300 文字生成。
- [x] `tests/test_losses.py`:自作 cross_entropy が torch 実装と一致(atol 1e-6)。
- [x] `notes/phase02_charlm.md`:LM の定式化、ln(V) 基準、bits/char の意味、日本語の文字語彙(数千種)が英語(数十種)と何が違うか。

## 実行と確認

```
uv run python scripts/phase02_data.py
uv run python scripts/phase02_train.py --model bigram
uv run python scripts/phase02_train.py --model mlp
uv run pytest tests/test_losses.py -v
```

期待:英語のみで bigram の val loss が約 2.5、MLP で約 2.0 以下。日英混在では ln(V) が大きくなり、loss の絶対値も上がるが、bits/char で比べると比較できる。

## 実験

- 文脈長を 1 / 4 / 8 / 16 にして val loss の変化を見る。
- temperature を 0.5 / 1.0 / 1.5 にして生成の「面白さ」と「壊れ方」を見る。
- 日本語のみ・英語のみ・混在で学習し、bits/char を比較する。
- Embedding 次元を 2 に落として可視化し、似た文字が近くに来るか見る。

## 完了条件

- [x] `tests/test_losses.py` が通る。
- [x] MLP LM の val loss が bigram を下回り、生成文が「それっぽく」なっている(サンプルを notes に貼る)。
- [x] `experiments/<日付>_phase02/` に loss 曲線と生成サンプルがある。

## 次の Phase への引き継ぎ

- 文字語彙の限界(日本語で数千、文脈が短い)が Phase 3 の Tokenizer の動機になる。
- `losses.py`、`sampling.py` は Phase 4・5 でそのまま拡張する。

## 変更履歴

- 2026-09-04:初版。
- 2026-09-04:完了。英語:bigram 2.48 / MLP 1.93(計画の期待値どおり)。日本語:語彙 3,200 で bigram 表が 1,024 万パラメータになり、MLP は過学習(lr 3e-3・hidden 128 で 3.82)。混在:lr 2e-3 で MLP 2.50 vs bigram NN 2.99。文脈長は 4〜8 が最良で 16 以上は悪化(Attention の動機)。追加:`--temperatures` 複数指定、`--plot-embedding`、`load_documents`(文書単位の train/val 分割。連結後に末尾を切ると val が日本語だけになる失敗を修正)。データ取得(`myllm/data/char_corpus.py`)は sonnet サブエージェントに委任し、レビュー後に採用。
