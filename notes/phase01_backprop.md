# Phase 01 — ニューラルネットの基礎:計算グラフ・逆伝播・optimizer

作成日:2026-09-04。コードは `myllm/autograd/`、実行記録は `experiments/20260904_phase01_*`。

## 1. 何を確かめたか

| 検証 | 結果 |
|---|---|
| 自作 autograd の勾配 vs PyTorch(float64) | 最大差 4.4e-16(丸め誤差のみ) |
| 自作 autograd の勾配 vs MLX(float32) | 最大差 6.4e-8(float32 の精度そのもの) |
| 自作 AdamW で 200 ステップ後のパラメータ vs PyTorch | 最大差 2.0e-15 |
| 同 vs MLX | 最大差 6.6e-6 |
| XOR(2→8→1、tanh、Adam lr 0.05、300 ステップ) | loss 0.727 → 0.0005、4/4 正解 |
| 有限差分との一致(`tests/test_autograd.py`) | 相対 1e-5 以内 |

つまり **「予測 → 誤差 → 勾配 → 更新」のループを、ライブラリなしで正しく書けた**。同じ初期値・同じデータなら、自作・PyTorch・MLX は同じ軌道を描く。違いは浮動小数点の精度だけ。

## 2. 計算グラフと連鎖律

`Value` は 1 つの数値と、「自分を作った演算とその入力」を持つ。forward で式を評価すると、同時に有向非巡回グラフ(DAG)ができる。

```
a=2, b=3, c=1        d = a*b        e = d + c        L = tanh(e)
  a ──┐
      ├─(*)─ d ──(+)─ e ──(tanh)─ L
  b ──┘        c ──┘
```

求めたいのは dL/da、dL/db、dL/dc。連鎖律で、

    dL/da = dL/de · de/dd · dd/da = (1 − tanh²(e)) · 1 · b

各ノードが知っているのは **自分の局所勾配だけ**(tanh なら 1 − t²、掛け算なら相手の値)。上流から「dL/d(自分の出力)」が届いたら、それに局所勾配を掛けて入力へ渡す。これが `_backward` の中身。

### grad を `+=` で累積する理由

同じノードが 2 か所で使われると、L への経路が 2 本になる。連鎖律の全微分は経路ごとの寄与の **和** なので、`=` で上書きすると片方の経路が消える。

    y = x*x + x    →   dy/dx = x(左の x から) + x(右の x から) + 1 = 2x + 1

`tests/test_autograd.py::test_grad_accumulates_when_node_reused` がこれ。PyTorch の `.grad` も同じ理由で累積し、だから毎ステップ `zero_grad()` が要る。

## 3. なぜトポロジカル順序が必要か

ノード v の `_backward` は、v.grad を使って入力へ勾配を渡す。だから **v.grad が完成してから** 呼ばなければならない。v.grad は v の下流すべてから寄与が届いて完成する。
「下流をすべて処理してから上流を処理する」順序 = トポロジカル順の逆。

実装は DFS の後順(post-order):子をすべて `topo` に入れた後に自分を入れる。すると `topo` は入力側が先、損失が最後になる。`reversed(topo)` で損失から順に `_backward` を呼べば、各ノードに到達した時点でその grad は完成している。

## 4. 演算ごとの局所勾配(value.py と対応)

| 演算 | 出力 | 入力への勾配 |
|---|---|---|
| a + b | a + b | ∂/∂a = 1, ∂/∂b = 1 |
| a · b | ab | ∂/∂a = b, ∂/∂b = a |
| a^n(n は定数) | a^n | n·a^(n−1) |
| exp(a) | e^a | e^a(= 出力そのもの) |
| log(a) | ln a | 1/a |
| tanh(a) | t | 1 − t² |
| relu(a) | max(0, a) | 1 (a > 0) / 0 (それ以外) |
| sigmoid(a) | s | s(1 − s) |

引き算・割り算・負号は「掛け算とべき乗の組み合わせ」で定義した(`a − b = a + (−1)·b`、`a / b = a · b^(−1)`)。局所勾配を新しく書く必要がなく、間違いが入る場所が減る。

## 5. optimizer:SGD → Momentum → Adam → AdamW

g = ∂L/∂p を毎ステップ計算した後、

| 手法 | 更新式 | 何を足したか |
|---|---|---|
| SGD | p ← p − lr·g | 勾配の逆方向へ一歩 |
| Momentum | v ← μv + g; p ← p − lr·v | 過去の勾配の慣性。谷の振動を抑える |
| Adam | m ← β₁m + (1−β₁)g; v ← β₂v + (1−β₂)g²; m̂ = m/(1−β₁ᵗ); v̂ = v/(1−β₂ᵗ); p ← p − lr·m̂/(√v̂ + ε) | パラメータごとに歩幅を自動調整(勾配が大きい方向は小さく) |
| AdamW | p ← p − lr·λ·p の後に Adam 更新 | 重み減衰を勾配から切り離す |

**バイアス補正(m̂, v̂)**:m, v は 0 から始まるので、序盤は真の平均より小さく見積もられる。1−βᵗ で割って補正する。t が大きくなると 1 に近づき、補正は消える。MLX の `AdamW` は既定で `bias_correction=False` なので、PyTorch と一致させるには `True` を渡す(compare スクリプトで対応)。

**Adam の L2 と AdamW の違い**:Adam に L2 正則化(g に λp を足す)を入れると、その λp も m と v に入る。勾配が大きいパラメータは v̂ が大きく、正則化項も割られて弱まる。つまり「よく動くパラメータほど減衰が効かない」。AdamW は減衰を p に直接掛けることでこの結合を切る。LLM の学習は事実上すべて AdamW。

## 6. 3 つの autograd の作法

```python
# 自作 / PyTorch:状態を持つ。backward が .grad に書き込む
loss = mse(model(x), y)
model.zero_grad()          # 前ステップの grad を消す
loss.backward()            # 各パラメータの .grad が埋まる
opt.step()                 # .grad を読んで p.data を更新

# MLX:関数変換。「損失を返す関数」から「損失と勾配を返す関数」を作る
def loss_fn(model, x, y):
    return mx.mean((model(x) - y) ** 2)
loss_and_grad = nn.value_and_grad(model, loss_fn)
loss, grads = loss_and_grad(model, x, y)   # grads はパラメータと同じ木構造の dict
opt.update(model, grads)
mx.eval(model.parameters(), opt.state)     # 遅延評価を確定
```

MLX には `.grad` も `zero_grad` もない。勾配は関数の戻り値として返ってくるので、累積の心配も、消し忘れもない。代わりに「損失関数はモデルを引数に取る純粋関数」として書く制約がある。Phase 5 以降の学習ループはこの形になる。

## 7. 実験

`scripts/phase01_xor.py` の引数を変えて観察(300 ステップ、hidden 8)。

| 設定 | 最終 loss | 正解 | 観察 |
|---|---|---|---|
| Adam lr 0.05(基準) | 0.00050 | 4/4 | 50 ステップで 0.005 まで落ちる |
| SGD lr 0.5 | 0.00893 | 4/4 | 解けるが Adam の 20 倍遅い。lr を 10 倍にしてもまだ遅い |
| Adam lr 0.5(10 倍) | 0.00001 | 4/4 | 発散しなかった。Adam は m̂/√v̂ で歩幅を正規化するので、この小さな問題では lr の許容範囲が広い。大きなモデルでは発散する(Phase 5 で見る) |
| tanh、隠れ層 8 層 | 0.47750 | 3/4 | 学習が極端に遅い。tanh の勾配 1 − t² ≤ 1 を 8 回掛けると勾配が消える(勾配消失) |
| ReLU、隠れ層 8 層 | 0.69315 | 2/4 | **ln 2 = 0.6931 で完全に止まった** = 出力が常に 0.5。U(−1/√n) 初期化で深く積むと信号が縮み、ReLU が全部 0 側に落ちて勾配がゼロになる(dead ReLU) |

深い網が学習できないこの 2 つの現象が、Transformer で **残差接続と正規化層(LayerNorm / RMSNorm)** が必須である理由(Phase 4)。

## 8. 精度についての観察

- 自作(Python float = float64)と PyTorch float64 は 1e-15 オーダーで一致。演算順序の違いによる丸め誤差だけ。
- MLX は GPU で float32。勾配の差 6e-8、200 ステップ後のパラメータ差 7e-6。誤差は学習で少しずつ蓄積するが、loss は 6 桁一致している。
- **Phase 4 のパリティテストで atol 1e-4 としているのはこの経験則から。** float32 同士の別実装なら 1e-5〜1e-6 の差は正常。

## 9. ハマった点

- 最初の比較で「勾配差 0.52」と出た。3 実装の loss は 8 桁一致していたので、勾配自体ではなく **平坦化の順序** の問題だと判断できた。自作側は `parameters()` がニューロンごとに `[w..., b]` を並べるのに対し、PyTorch / MLX は層ごとに `W.ravel()` → `b`。順序を揃えて解決。
  教訓:実装を比較するときは **まず loss が一致するかを見る**。loss が一致して勾配が違うなら、比較コードの方を疑う。
- 自作版は 200 ステップに 93 秒(PyTorch 0.13 秒、MLX 0.34 秒)。スカラーを 1 個ずつ Python で処理しているため。これが「テンソル演算を GPU にまとめて投げる」フレームワークの存在理由。

## 10. 次の Phase へ

- 自作 autograd はここで凍結。Phase 2 からは PyTorch を使い、softmax と cross-entropy を自作する。
- 「次トークン予測」は本質的に多クラス分類。XOR の二値分類(sigmoid + BCE)を V クラス(softmax + CE)に広げる。
