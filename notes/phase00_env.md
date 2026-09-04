# Phase 00 — 開発環境:実測値と考察

作成日:2026-09-04。対応する計画は `plans/plan_00.md`、生データは `experiments/20260904_bench/metrics.jsonl`。

## 1. 環境

| 項目 | 値 |
|---|---|
| チップ | Apple M1 Max(8P + 2E コア、GPU 32 コア)、ユニファイドメモリ 32GB、公称帯域 400GB/s |
| OS | macOS(Darwin 25.5.0、arm64) |
| Python | 3.12.12(uv が自動取得。`.python-version` で固定) |
| PyTorch | 2.14.0、MPS 利用可 |
| MLX | 0.32.2、既定デバイス GPU |
| NumPy | 2.5.2 |

## 2. 実測結果(`make bench`、フル設定)

ベンチ用モデル:vocab 32,000、d_model 512、4 層、8 heads、seq 512、batch 16。パラメータ 45.6M(入力 Embedding 16.4M と出力 head 16.4M を共有していないため大きい)。20 ステップの forward + backward + AdamW 更新を計測。

| 項目 | PyTorch(MPS) | MLX(GPU) |
|---|---|---|
| 4096² 行列積 fp32 | 8.71 TFLOPS | 8.44 TFLOPS |
| 4096² 行列積 半精度 | 9.46 TFLOPS(fp16) | 7.97 TFLOPS(bf16) |
| 1GiB コピー帯域(読み + 書き) | 374 GB/s | 357 GB/s |
| 学習 fp32 | 24,100 tok/s(340 ms/step、ピーク 8.0GB) | 20,800 tok/s(393 ms/step、ピーク 6.6GB) |
| 学習 bf16 | 未計測(§4 参照) | **30,100 tok/s**(272 ms/step、ピーク 3.3GB) |

M1 Max GPU の fp32 理論値は約 10.4 TFLOPS。行列積は両フレームワークとも 8 割強まで出ている。帯域は公称の 9 割。

## 3. 理論:なぜこの数字を測ったのか

### 帯域律速

LLM の推論・学習で GPU がやることの大半は「重みをメモリから読んで掛ける」こと。行列積は計算量 2n³ に対してデータ量 3n² なので n が大きければ計算律速だが、
Attention の softmax、LayerNorm、活性化関数、optimizer の更新、KV Cache の読み出しはすべて **要素ごとの演算 = 帯域律速** になる。
だから「TFLOPS」と「GB/s」の両方を測る。M1 Max は帯域 400GB/s で、これは新しい M4 無印(120GB/s)よりずっと速い。容量 32GB だけが上限になっている。

### 学習 1 ステップの計算量の目安

パラメータ数 N のモデルにトークン T を学習させる FLOPs ≈ 6NT(forward 2NT + backward 4NT)。
ただし Embedding の参照は行列積ではないので N から除く。出力 head は行列積なので含める。
ベンチモデルでは N_compute ≈ 29M(45.6M − Embedding 16.4M − 位置埋め込み 0.3M)なので、bf16 の 30.1K tok/s は 6 × 29M × 30.1K ≈ 5.2 TFLOPS の実効値、行列積ピークの約 6 割。
この「MFU(Model FLOPs Utilization)6 割」が M1 Max + MLX の現実的な上限だと分かった。

### PyTorch(MPS)と MLX の違い

| 観点 | PyTorch(MPS) | MLX |
|---|---|---|
| 実行モデル | 即時実行。演算を呼ぶと GPU にキューされる。計測前に `torch.mps.synchronize()` が必要 | **遅延評価**。`mx.eval()` を呼ぶまで計算グラフを溜めるだけ。計測は `mx.eval` の完了で取る |
| autograd の書き方 | テンソルに `requires_grad`、`loss.backward()` で `.grad` に勾配が溜まる(状態を持つ) | `nn.value_and_grad(model, loss_fn)` が「損失と勾配を返す新しい関数」を作る(**関数変換**、状態を持たない) |
| optimizer | `opt.step()` がパラメータを in-place 更新 | `opt.update(model, grads)` の後 `mx.eval(model.parameters(), opt.state)` で確定 |
| メモリ | CPU テンソルと GPU テンソルを `.to("mps")` で移す(コピーは発生しない扱いだが API 上は別デバイス) | すべて同じ配列。デバイス移動という概念がほぼない |
| bf16 | M1 世代では MPS の bf16 サポートが限定的 | bf16 が普通に使える |

Phase 1 以降、この 2 つの作法の違いを毎回意識する。特に MLX の「関数変換型 autograd」は、Phase 1 で自作するスカラー autograd(PyTorch 型)とは考え方が違うので、両方を書いて比べる。

## 4. 考察

1. **半精度は「計算」を速くしない。「メモリ」を速くする。**
   行列積だけ見ると bf16(MLX)は fp32 より遅い(7.97 vs 8.44 TFLOPS)。M1 世代の GPU に bf16 の専用演算器がないため。
   それでも学習全体は bf16 で 1.45 倍速く、ピークメモリは半分(6.6 → 3.3GB)。帯域律速の部分(softmax、norm、optimizer)が半分のバイト数で済むから。
   結論:**Phase 5 以降の MLX 学習は bf16 を既定にする。** 大きいモデルほど効く。

2. **fp32 同士なら PyTorch の方が 15% 速い。** `nn.TransformerEncoderLayer` が融合カーネル(SDPA)を使うため。MLX でも `mx.fast.scaled_dot_product_attention` を使えば縮まるはず(Phase 5 の実験項目)。
   ただし本番は MLX bf16 なので総合では MLX が速い。

3. **同一プロセスで PyTorch と MLX を続けて測ると干渉する。** 最初の実装では PyTorch の直後に測った MLX の帯域が 50GB/s(単体なら 357GB/s)まで落ちた。
   PyTorch の MPS アロケータが確保したまま返さない GPU メモリの影響と考えられる。ベンチはフレームワークごとに子プロセスに分けた。
   教訓:**両フレームワークを同じプロセスで同時に動かさない。** Phase 4 のパリティテストでは重みを numpy 経由で受け渡し、比較は小さなテンソルで行う。

4. **モジュールシャドーイング。** `myllm/model/torch/` という名前は `import torch` がローカルパッケージに解決される事故を招くため `torch_ref/`、同様に `mlx_impl/` に改名した。サードパーティのトップレベル名をサブパッケージ名に使わない。

## 5. 以降の計算予算(暫定。Phase 5 で自作モデルの実測に置き換える)

前提:MLX bf16、実効 5 TFLOPS(MFU 6 割)、FLOPs ≈ 6 × N_compute × T。tie_embeddings なので出力 head の行列積は N_compute に含め、Embedding 参照は除く。
小さいモデルはカーネル起動などの固定コストで MFU が下がるため、tiny は控えめに見る。

| モデル | 構成 | N_compute | 見込み tok/s | 学習トークン | 見込み時間 |
|---|---|---|---|---|---|
| tiny(v0.1) | d 256、6 層、vocab 32K | 約 13M | 40K〜60K | 100M | 30〜40 分 |
| small(v0.2) | d 512、8 層 | 約 41M | 約 20K | 400M | 約 5.5 時間 |
| base(v1.0) | d 768、12 層 | 約 110M | 7K〜10K | 1B〜2B | 1.2〜3.3 日 |
| v1.5(任意) | d 1024、24 層 | 約 330M | 2.5K〜3.5K | 3B〜5B | 10〜23 日 |

メモリ:ベンチモデル(45M、16×512 トークン)の bf16 ピークが 3.3GB だったので、base(125M、16×1024 トークン)でも 10GB 前後に収まる見込み。32GB の壁には当たらない。v1.5 は勾配チェックポイントなしでも入る可能性が高いが、要確認。

**結論:v1.0 を 1B トークンで学習するのに 1.5 日前後。** `caffeinate` と checkpoint / resume(Phase 5 で実装)が必須。2B トークンにするかは v0.2 の loss 曲線を見て決める。

## 6. ハマった点の記録

- `mx.utils` は存在しない。`from mlx.utils import tree_flatten` が正しい。
- `print` のバッファリングで、親プロセスの出力が子プロセスの出力の後に出た。`flush=True` で解決。
- ruff の N812 は `import torch.nn.functional as F` を叱るが PyTorch の慣習なので pyproject で無効化した。

## 7. 次の Phase へ

- Phase 1 では、同じ MLP を「自作スカラー autograd」「PyTorch」「MLX」の 3 通りで書き、勾配が一致することを確かめる。§3 の作法の違いを実際に手で触る。
- 計算予算表(§5)は Phase 5 で自作 Transformer の実測に置き換え、`plans/plan_06.md` を更新する。
