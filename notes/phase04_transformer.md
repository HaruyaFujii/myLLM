# Phase 04 — Transformer

作成日:2026-09-04。コードは `myllm/model/config.py`、`myllm/model/torch_ref/`(参照実装、以降凍結)、`myllm/model/mlx_impl/`(主実装)、`myllm/model/convert.py`。記録は `experiments/20260904_phase04_*`。

## 1. 何を作ったか

| 部品 | ファイル | 中身 |
|---|---|---|
| 設定 | `config.py` | `ModelConfig`。フラグで GPT-2 型 / Llama 型を切替。パラメータ数の解析的な見積り `n_params()` |
| 正規化 | `norm.py` | `LayerNorm`(平均・分散・bias)と `RMSNorm`(二乗平均のみ) |
| 位置 | `rope.py` | RoPE の cos / sin 事前計算と rotate_half 方式の適用 |
| MLP | `mlp.py` | `GELUMLP`(GPT-2)と `SwiGLU`(Llama) |
| 注意 | `attention.py` | 単頭 → 多頭 → causal → GQA。`CausalSelfAttention` |
| ブロック | `block.py` | Pre-Norm の残差ブロック |
| 本体 | `model.py` | Embedding → ブロック × L → Norm → lm_head(tie 可)。`inputs_embeds` 入力も可 |

同じものを MLX でも実装し(`mlx_impl/`、機械的な移植は sonnet に委任してレビュー)、`tests/test_parity.py` で **同じ重み・同じ入力で logits が一致**することを 3 構成(GPT-2 型 / Llama GQA / Llama MQA untied)で確認した。差は最大 4e-7(float32 の丸め誤差)。全テスト 73 件 pass。

## 2. 文字コーパスでの検証(英語、d_model 128、4 層、seq 64、1000 ステップ、0.8M パラメータ)

| モデル | val loss | bits/char |
|---|---|---|
| Phase 2 の MLP(文脈 8、67K params、3000 ステップ) | 1.928 | 2.78 |
| GPT-2 型 Transformer | 1.783 | 2.57 |
| **Llama 型 Transformer** | **1.611** | **2.32** |

生成(Llama 型、T=0.8):

```
HENRY BOLINGBROKE:
Whose good death, thou porcius, and come all
To renow my father well.
RICHARD:
I seek, the people's now the crown of my prayers.
```

Phase 2 の MLP では出鱈目だった単語が、実在する登場人物名や英単語になった。文脈 64 文字を「どこを見るか学習して」使えるようになった効果。同じパラメータ数で Llama 型は GPT-2 型より 10% 良い(§5 で分解)。

## 3. Attention の式と shape

    x (B, T, d)
    Q = x Wq  → (B, T, d)  → ヘッドに分割 → (B, H, T, hd)      hd = d / H
    K = x Wk  → (B, T, H_kv·hd) → (B, H_kv, T, hd)
    V = x Wv  → 同上
    scores = Q Kᵀ / √hd            (B, H, T, T)   … i 行 j 列 = トークン i がトークン j をどれだけ見るか
    scores[i, j > i] = −∞          causal:未来を見ない
    W = softmax(scores)            行ごとに和 1
    out = W V                      (B, H, T, hd)  … 参照したトークンの V の重み付き和
    → ヘッドを結合 (B, T, d) → Wo → (B, T, d)

- **√hd で割る理由**:Q・K の各成分が分散 1 なら内積の分散は hd。割らないと hd = 256 で softmax がほぼ one-hot になり(`test_attention_scale_is_sqrt_head_dim`:最大重みの平均 0.9 以上)、勾配が消える。
- **多頭**:d 次元を H 個の部屋に分け、それぞれ別の Q K V で注意を計算する。ヘッドごとに違う「見方」を学べる(§6 のヒートマップ)。
- **GQA**:K・V のヘッドを H_kv 個に減らし、H / H_kv 個の Q ヘッドで共有する。パラメータと Phase 5 の KV Cache が減る。文字モデルの実験では kv_heads を半分にしても性能差はなかった。
- **MLP との役割分担**:Attention はトークン **間** で情報を混ぜる。MLP は各トークンを **個別に** 変換する。Transformer ブロックはこの 2 つを残差で積む。

## 4. RoPE の導出

位置 m のクエリ q と位置 n のキー k の内積が **m − n だけ** に依存するようにしたい。

hd 次元を 2 次元の組 (x₁ᵢ, x₂ᵢ)(i = 0 … hd/2 − 1)に分け、組 i を角度 m·θᵢ だけ回転する(θᵢ = theta^(−2i/hd))。回転行列 R(α) は R(α)ᵀ R(β) = R(β − α) を満たすので、

    (R(mθᵢ) q)·(R(nθᵢ) k) = q·R((n−m)θᵢ) k

となり、絶対位置 m, n は消えて差だけが残る(`test_rope_inner_product_depends_only_on_relative_position`)。回転は長さを変えないので、位置情報を足しても表現の大きさは変わらない(`test_rope_preserves_norm`)。

組ごとに周波数 θᵢ が違う:低い i は速く回り「近距離の細かい位置」を、高い i はゆっくり回り「遠距離の粗い位置」を表す。theta を大きくすると全体がゆっくり回り、長い系列でも角度が一周しにくくなる。

実装は Llama 方式(ベクトルを前半・後半に分けて組にする)。元論文の隣接ペア方式と数学的には同等だが並びが違う。MLX の `mx.fast.rope(traditional=False)` と同じ並びにしてある(Phase 5 で高速版に置き換えるときのため)。

## 5. GPT-2 型 → Llama 型で変わるもの

| 部品 | GPT-2 型 | Llama 型 | 効果 |
|---|---|---|---|
| 正規化 | LayerNorm(平均を引く、bias あり) | RMSNorm(二乗平均で割るだけ) | 計算が軽く性能は同等。パラメータ半減 |
| 活性化 | GELU(d → 4d → d) | SwiGLU(gate と up の 2 本、d → 8/3 d) | ゲートで「どの成分を通すか」を選ぶ。同パラメータ数で loss が下がる |
| 位置 | 学習位置埋め込み(絶対位置、max_seq_len 個) | RoPE(相対位置、パラメータなし) | 学習長より長い系列に外挿できる(§7) |
| bias | Linear に bias あり | なし | パラメータ削減、性能差なし |
| K・V | MHA | GQA | KV Cache 削減 |

文字モデルでの一括比較は 1.783 → 1.611。個別の寄与は Phase 11 のアブレーションで分解する。

## 6. Attention ヒートマップ(`experiments/20260904_phase04_char_transformer/attention_llama.png`)

"First Citizen:\nBefore we proceed" を入力し、4 層 × 4 ヘッドの重みを描いた(行 = クエリ位置、列 = キー位置、左下三角のみ非零 = causal)。

- **L0 のヘッドはほぼ対角線の 1 つ下**:直前の 1 文字を見る。bigram 相当の情報をまず集めている。
- **L0 H2、L1 H1 は縦の帯**:改行・コロン・空白の位置を多くのクエリが見ている。「今どの単語・どの行にいるか」の基準点(区切り文字)への注意。
- **L3 は広く薄い**:先頭の "First Citizen" 付近まで戻って見るヘッドがある。深い層ほど遠くの文脈を混ぜる。
- 層が深くなるほど対角線がぼやける。浅い層で局所、深い層で大域、という役割分担が自然に生まれている。

## 7. 実験

### ヘッド数(Llama 型、パラメータ数ほぼ同じ)

| heads(kv) | val loss |
|---|---|
| 1 (1) | 1.641 |
| 4 (2) | 1.610 |
| 8 (4) | 1.607 |

1 → 4 で改善、4 → 8 はほぼ同じ。複数の「見方」を並列に持てることが効く。ただし head_dim が小さくなりすぎる(hd = 16)と頭打ち。

### RoPE の theta と長さ外挿(学習長 64、評価長 128)

| 位置符号化 | val(長さ 64) | val(長さ 128) | 悪化 |
|---|---|---|---|
| RoPE theta 10000 | 1.609 | 1.679 | +0.07 |
| RoPE theta 100000 | **1.595** | 1.692 | +0.10 |
| 学習位置埋め込み(GPT-2) | 1.761 | **2.717** | **+0.96** |

学習位置埋め込みは位置 64〜127 の埋め込みを一度も学習していないため、長い系列で崩壊する。RoPE は相対位置なので緩やかな悪化で済む。theta を 10 倍にすると学習長では少し良いが、外挿ではむしろ悪い。「theta を大きくすれば長文に強い」は、長文で **追加学習する** 場合の話であり、短い系列だけで学習しても外挿は改善しない。

## 8. PyTorch と MLX の書き方の違い(移植で出た差分)

| PyTorch | MLX | 備考 |
|---|---|---|
| `register_buffer(..., persistent=False)` | アンダースコア始まりの属性 `self._rope_cos` | MLX は `mx.array` 属性を全部パラメータ扱いする。`_` で除外 |
| tie 時 `lm_head.weight = tok_emb.weight`(同一オブジェクト) | tie 時 `lm_head` を作らず `tok_emb.as_linear(h)` | 名前集合を揃えるため |
| `.view(B,T,H,hd).transpose(1,2)` | `.reshape(B,T,H,hd).transpose(0,2,1,3)` | MLX の transpose は全軸を明示 |
| `masked_fill(~mask, -inf)` | `-inf` の加算マスクを足す | MLX に masked_fill はない |
| `repeat_interleave(rep, dim=1)` | `mx.repeat(k, rep, axis=1)` | `mx.tile` だと並びが違う(要注意) |
| `x.float()` / `.to(dtype)` | `x.astype(mx.float32)` / `.astype(dtype)` | |
| `self.apply(init_fn)` | `named_modules()` を走査して新しい配列を再代入 | MLX 配列はイミュータブル |
| `bias = None` | bias 属性を作らない | `"bias" in self` で存在確認(Module は dict) |

`myllm/model/convert.py` は `named_parameters()` の名前で両実装をつなぐ。名前と形が一致しなければ例外を出す。

## 9. パラメータ数(`config.py` の見積り = 実装と一致、テスト済み)

| 構成 | 合計 | Embedding 除く | 備考 |
|---|---|---|---|
| tiny(d 256、6 層、vocab 32808) | 12.8M | 4.4M | `configs/model/tiny.yaml`。Embedding 8.4M が 2/3 を占める |
| small(d 512、8 層) | 40.4M | 23.6M | Phase 6 |
| base(d 768、12 層、d_ff 2048) | 100.7M | 75.5M | Phase 6。計画の「125M」より小さいのは語彙 32K を tie しているため |

計画では tiny を「約 10M」としていたが、32K 語彙の Embedding だけで 8.4M あるので 12.8M になる。学習コスト(FLOPs)に効くのは Embedding 除く 4.4M + 出力層の行列積なので、Phase 0 の予算表とは矛盾しない。

## 10. ハマった点

- `RMSNorm` を常に float32 で計算していたため、float64 のテストで 1e-7 の差が出た。半精度のときだけ昇格するよう修正。
- パリティテストの前提は「名前の一致」。tie 時の `lm_head`、RoPE テーブル、LayerNorm の bias の 3 点で torch と MLX のパラメータ集合がずれやすい。移植の指示書にこの 3 点を明記して一度で通った。
- 実験スクリプトの評価は毎回同じ乱数窓で行う(`evaluate` 内で seed 固定)。そうしないと run 間の val loss が比較できない。

## 11. 次の Phase へ

- `torch_ref/` はここで凍結。参照とパリティテストにだけ使う。
- Phase 5 は MLX 主実装で学習ループを書く。`mx.fast.scaled_dot_product_attention` への置き換えは自作版との一致を確認してから。
- KV Cache(Phase 5)は `CausalSelfAttention` に `start_pos` と cache を渡す形で足す。RoPE の `apply_rope(..., start_pos)` は既にそれを見込んである。
