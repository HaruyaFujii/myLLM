# Phase 05 — MyLLM v0.1:学習ループと最初の事前学習

作成日:2026-09-04。コードは `myllm/training/{config,loop,optimizer,schedule,losses_mlx}.py`、`myllm/data/{tokenize,dataset}.py`、`myllm/inference/{kv_cache,sampling_mlx,generate}.py`、`scripts/{train,generate}.py`。記録は `experiments/20260904_v0_1*`。

## 1. 結果サマリ

**MyLLM v0.1 = 12.8M パラメータ(tiny)、100M トークン、42 分、平均 39,700 tok/s。**

| 指標 | 英語(TinyStories val) | 日本語(Wikipedia val) |
|---|---|---|
| val loss(nats) | **1.766** | 4.948 |
| perplexity | 5.85 | 141 |
| bits / byte | 0.650 | 1.596 |
| 学習トークン | 約 85M(0.84 エポック) | 約 15M(2.7 エポック) |

val loss の推移(en / ja):step 250 で 2.95 / 6.90 → 750 で 2.18 / 5.74 → 1750 で 1.89 / 5.19 → 3051 で 1.76 / 4.92。英語は終盤も下がり続けており、データもまだ 1 エポック未満なので、もっと学習すれば下がる。

生成(final、T=0.8、top-p 0.95):

```
Once upon a time, there was a little boy named Timmy. Timmy loved to go to the zoo with his mommy and daddy.
One day, Timmy saw a big cow in the zoo. He wanted to eat it, but his mommy said it was too big for him.
```

```
Lily and Ben were playing in the garden when they saw a big, brown bear. The bear was hungry and wagged its tail.
"Look, a bear!" Lily said. "Can we eat it?"
```

英語は文法・会話の引用符・段落構成が TinyStories そのもので、登場人物の名前も一貫する。意味は時々おかしい(「牛を食べたい」「熊がしっぽを振る」)が、これは 12.8M パラメータの世界知識の限界。
日本語は Wikipedia の体裁(「脚注」「出典」「関連項目」、人名リスト、「（+ 2004年）」)を再現するが、文の意味は通らない。15M トークンの日本語で 4 層の Transformer に文法以上を学ばせるには足りない。

**greedy(T=0)は繰り返しに落ちる**:「2016年に「日本大震災」を受賞した。」を延々と繰り返す。小さな LM の典型で、確率最大のトークンを選び続けると同じ周期に閉じ込められる。temperature / top-p が「ランダム性のため」ではなく「繰り返しからの脱出」に効いていることが分かる(Phase 12 で repetition penalty を検討)。

KV Cache の効果:100 トークン生成で 306 tok/s(キャッシュあり)vs 164 tok/s(なし)。系列が長くなるほど差が開く。

## 2. データの形

| 段階 | 形式 | 大きさ |
|---|---|---|
| 生データ | JSONL(1 行 1 文書) | TinyStories 400MB(44 万文書)、日本語 Wikipedia 25MB(1,090 文書) |
| トークン列 | uint16 の `.bin`(memmap) | 英 101.1M + 日 5.6M トークン(train)、val は文書単位で 1% |
| 学習バッチ | (16, 512) の int32 × 4 マイクロバッチ | 32,768 トークン / ステップ |

- 文書の間に `<|endoftext|>` を挟んで 1 本に連結し、ランダムな位置から 513 トークンの窓を切る。窓が文書境界をまたいでもよい(モデルは `<|endoftext|>` の後で文脈が切れることを学ぶ)。
- 語彙 32,808 < 65,536 なので uint16。1B トークンでも 2GB。memmap なので必要なページだけ読む。
- 符号化は Phase 3 で一致を確認した HF tokenizers 版を使い、107M トークンを 28 秒で処理した(自作版なら日本語部分だけで数十分)。
- 英:日 = 0.85:0.15 の重みでソースを選ぶ。日本語データは 5.6M トークンしかないので、100M トークンの学習中に約 2.7 回見ることになる(英語は 0.84 回)。

## 3. 学習ループの構成(`loop.py`)

```
for step:
    grads = 0
    for micro in range(grad_accum_steps):          # 4 回
        x, y = dataset.sample_batch(16)             # (16, 512)
        loss, g = value_and_grad(model)(x, y)       # forward + backward(bf16)
        grads += g                                  # 勾配を足す(メモリは 1 マイクロバッチ分で済む)
    grads /= grad_accum_steps
    grads, norm = clip(grads, 1.0)                  # L2 ノルムが 1 を超えたら縮める
    lr = schedule(step)                             # warmup → cosine
    optimizer.update(model, grads)                  # AdamW(fp32 マスター)
    mx.eval(...)                                    # ここで初めて GPU が動く
```

- **勾配累積**:大きなバッチを小さく分けて勾配を足す。数学的には同じ勾配で、メモリは 1 マイクロバッチ分。batch 32 で 10.5GB、16 × 2 で 5.4GB(同じ実効バッチ)。
- **勾配クリッピング**:全パラメータをまとめたノルムで縮める(方向は変えない)。loss spike のときの暴発を防ぐ保険。
- **MLX の遅延評価**:`mx.eval` を呼ぶまで計算グラフが溜まるだけ。マイクロバッチごとに eval してグラフが巨大化しないようにする。

### 混合精度(`optimizer.py`)

重みは bf16(メモリ半分・帯域律速の部分が速い。Phase 0 の実測で 1.45 倍)。しかし bf16 は仮数部 7 ビットしかなく、lr · m̂/√v̂ ≈ 1e-5 の更新は重み(≈ 0.02)に足すと丸めで消える。
そこで optimizer が **float32 のマスター重み** を持つ:更新は fp32 で計算し、結果を bf16 に丸めてモデルへ戻す。次のステップの勾配は bf16 の重みで計算されるが、積み上がった小さな更新はマスターに残っている(`test_adamw_bf16_params_keep_fp32_master`)。

重み減衰は 2 次元以上のパラメータ(行列)にだけ掛け、RMSNorm の scale(1 次元)には掛けない(標準的な作法)。

### スケジュール(`schedule.py`)

線形 warmup(200 ステップ)→ cosine で peak の 1/10 まで。序盤は Adam の v̂ がまだ小さく更新が大きくなりがちなので、lr を 0 から上げる。終盤に lr を下げることで谷底に落ち着く。

## 4. KV Cache と生成(`kv_cache.py`、`generate.py`)

自己回帰生成は 1 トークンずつ伸ばす。素朴には毎回全系列を forward するので系列長の 2 乗のコスト。過去の K・V は変わらない(causal)ので層ごとに保存し、新しいトークンの K・V だけ計算して連結する。
`tests/test_kv_cache.py` で「キャッシュありの逐次 forward」と「全系列を 1 回 forward」の logits が一致すること、学習位置埋め込みでも位置がずれないことを確認した。

メモリは 層数 × 2 × B × H_kv × T × head_dim × 2 バイト。tiny(6 層、kv 2、hd 64)で T = 512 なら 1.5MB / 系列。GQA で H_kv を減らした効果がそのまま出る。

サンプリングは temperature / top-k / top-p(nucleus)。top-p は累積確率 p までの候補に絞るので、分布が尖っていれば少数・平らなら多数と、候補数が自動で変わる。

## 5. 実験

### lr 掃引(200 ステップ、warmup 50、実効バッチ 32,768 トークン)

| peak lr | train loss @200 | val 英 | val 日 | 観察 |
|---|---|---|---|---|
| 3e-4 | 4.42 | 3.62 | 7.54 | 遅い |
| **1e-3** | 3.77 | **2.95** | **7.04** | 最良 |
| 3e-3 | 3.92 | 2.95 | 7.82 | 英語は同等だが日本語が悪い。step 50 で勾配ノルム 4.4 に跳ねた(クリッピングが効いた) |
| 1e-2 | 4.78 | 4.15 | 7.38 | 発散(NaN)はしないが明確に悪い。クリッピングが暴発を抑えているだけで、学習は進まない |

Phase 2 の MLP(1.9M パラメータ)では lr 1e-2 が高すぎて 2e-3 が必要だった。12.8M の Transformer では 1e-3。**モデルが大きくなるほど最適 lr は下がる**という一般則どおりで、v1.0(101M)では 6e-4 を初期値にする(`configs/train/v1_0.yaml`)。

### 自作 attention vs `mx.fast.scaled_dot_product_attention`(bf16、batch 16 × 512)

| | ms / マイクロバッチ | tok/s | ピークメモリ |
|---|---|---|---|
| 自作(scores を実体化) | 194 | 42,300 | 5.9 GB |
| mx.fast(融合カーネル) | 176 | 46,700 | 5.5 GB |

出力は一致(`test_fast_attention_matches_manual`、GQA 含む)。融合カーネルは (B, H, T, T) のスコア行列を書き出さないので速くて省メモリ。tiny(seq 512)では 10% 差だが、系列が長くなるとスコア行列は T² で増えるので差は開く。本番は fast を使う。

### 自作 AdamW vs `mlx.optimizers.AdamW`

自作(fp32 マスター付き)7.7 ms/step、公式 6.0 ms/step。1 ステップ 800 ms のうち 1% なので、自作のままでよい。

### 日本語比率

v0.1 は 0.85 : 0.15。日本語データが 5.6M トークンしかなく、比率を上げると同じ文書を何度も見ることになるため、この Phase では比率の実験はせず Phase 6(日本語 300M トークン)で行う。

## 6. ハマった点

- **cross-entropy のメモリ**。最初の実装は logits (16,384 × 32,808) を float32 に上げて log_softmax 全体を実体化していた。1 配列 2.1GB × 中間配列数 × backward 分でメモリが溢れ、1,656 tok/s(想定の 1/30)しか出なかった。
  −log softmax(z)_y = logsumexp(z) − z_y と書き直し、`mx.logsumexp`(融合カーネル)と正解位置の値だけで計算するようにして 47,000 tok/s。**語彙が大きいモデルでは出力層の中間配列が最大のメモリ消費者。** 数式を「何を実体化するか」の観点で書き直すのが効く。
- optimizer の状態を「木」で持つと、パラメータのないモジュール(Dropout)の空辞書が保存・復元で消えて構造がずれ、`KeyError` になった。パラメータ名をキーにした平らな辞書に変えて解決。
- 学習の途中(step 1,300 付近)から tok/s が 42K → 40K に 5% 落ちた。同じマシンで Phase 6 のデータパイプライン(CPU)を並走させたため。GPU の学習でも、データ供給は Python(CPU)なので競合する。本番の長時間学習中は重い CPU ジョブを避ける。
- 生成のテストで「3 番目のトークンを停止トークンにする」と書いたが、未学習モデルは同じトークンを繰り返すので 1 番目で止まってしまった。テストの前提(トークンが異なる)を確認せずに書いた自分のミス。

## 7. 次の Phase へ

- 実測 39.7K tok/s(tiny、12.8M)を Phase 6 の予算に反映済み(`plans/plan_06.md`):v0.2(40M)約 7 時間、v1.0(101M)約 2.3 日。
- 日本語の質はデータ量の問題。Phase 6 で日本語を 300M トークンに増やし、`EpochTokenDataset` で重複なく 1 周ずつ見る。
- `Trainer` / `AdamW` / `generate` はそのまま Phase 6 以降で使う。Phase 6 で足すのは時間ベース checkpoint(実装済み)と `caffeinate` 運用。
- greedy の繰り返しは Phase 7 の評価(生成ベースのタスク)で問題になるので、評価では temperature 0 でも `max_tokens` を短くする。
