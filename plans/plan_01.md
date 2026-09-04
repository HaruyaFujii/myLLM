# Phase 01 — ニューラルネットの基礎

## 目的

「モデルが予測を間違える → 誤差を計算 → 勾配を計算 → 重みを更新 → 少し賢くなる」を、自分で書いた autograd で確認する。同じ MLP を autograd 版 / PyTorch 版 / MLX 版で実装し、勾配が一致することを見る。

## なぜ今これをやるか

Transformer の学習ループはこの Phase のループと同型である。ここで backprop と optimizer を自分の手で書いておくと、後で PyTorch や MLX の autograd を「中身が分かった上で」使える。MLX の関数変換型 autograd の作法もここで慣れる。

## 理論キーワードと読むもの

- 計算グラフ、連鎖律、トポロジカル順序での逆伝播、局所勾配。
- 損失関数(MSE、cross-entropy)、活性化関数(tanh、ReLU、GELU)。
- SGD、momentum、Adam(Kingma & Ba 2014)、AdamW(Loshchilov & Hutter 2017)の違い。
- 勾配チェック(有限差分)。
- 読むもの:Karpathy「micrograd」動画と repo、CS231n「Backpropagation」ノート、Adam 論文 §2。

## 実装タスク

- [x] `myllm/autograd/value.py`:`Value` クラス。`+ - * / ** exp log tanh relu`、`backward()`(トポロジカルソート)。
- [x] `myllm/autograd/nn.py`:`Neuron`、`Layer`、`MLP`、`parameters()`、`zero_grad()`。
- [x] `myllm/autograd/optim.py`:`SGD`、`Adam`、`AdamW`(スカラー版)。
- [x] `myllm/autograd/loss.py`:`mse`、`binary_cross_entropy`。
- [x] `scripts/phase01_xor.py`:XOR を autograd 版で学習、loss 曲線を PNG 保存。
- [x] `scripts/phase01_compare.py`:同じ MLP・同じ初期重みで autograd / torch / mlx を学習し、各ステップの loss と勾配を突き合わせる。
- [x] `tests/test_autograd.py`:ランダム式の勾配を torch と比較(atol 1e-6)、有限差分との比較。
- [x] `notes/phase01_backprop.md`:連鎖律の導出、なぜトポロジカル順序が必要か、Adam の各項の意味、MLX の `value_and_grad` と torch の `backward()` の作法の違い。

## 実行と確認

```
uv run python scripts/phase01_xor.py
uv run python scripts/phase01_compare.py
uv run pytest tests/test_autograd.py -v
```

期待:XOR の loss が 0.01 以下まで下がる。3 実装の勾配が atol 1e-5 で一致する(浮動小数点順序の差を許容)。

## 実験

- 学習率を 10 倍・1/10 にして発散と収束の違いを見る。
- SGD と Adam で同じ問題を解き、ステップ数の差を見る。
- tanh と ReLU を入れ替え、深い MLP(8 層)で勾配消失を観察する。

## 完了条件

- [x] `tests/test_autograd.py` が通る。
- [x] `experiments/<日付>_phase01/` に 3 実装の loss 曲線 PNG と metrics.jsonl がある。
- [x] `notes/phase01_backprop.md` が書かれている。

## 次の Phase への引き継ぎ

- 自作 autograd は Phase 2 以降使わない(教育用として凍結)。Phase 2 からは torch を使う。
- `Adam` の実装は Phase 5 の MLX 版 AdamW の下書きになる。

## 変更履歴

- 2026-09-04:初版。
- 2026-09-04:完了。勾配は PyTorch と 4.4e-16、MLX と 6.4e-8 で一致。AdamW 200 ステップ後のパラメータも一致(2e-15 / 6.6e-6)。追加実装:`Value.sigmoid`、`SGD(momentum)`、`binary_cross_entropy`、`MLP.export_weights / flat_grads / flat_params`(他フレームワークとの比較用)。教訓:比較時はパラメータの平坦化順序を先に揃える(§9 in notes)。
