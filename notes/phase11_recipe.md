# Phase 11 — 自分だけのレシピ(アブレーション・スケーリング則・MyArchitecture)

## 1. 目的と設計(結果は §3 以降に追記)

Phase 4〜10 で「こうすると良いはず」と置いてきた設計判断(RoPE、RMSNorm、SwiGLU、GQA、語彙 32K、
日英 0.8 : 0.2、lr など)を **同じ条件で 1 要因ずつ変えて** 測り、v1.0 のレシピを数字で説明できるようにする。

### 1.1 計画からの縮小(2026-09-16)

plan_11 は「v0.2 規模(約 30M、300M トークン)、seed 2 本ずつ」だが、1 run 5 時間 × 26 run = 130 時間になる。
次のように縮めて **合計 1 日程度** に収める。

| 項目 | 計画 | 実施 | 理由 |
|---|---|---|---|
| 規模 | 30M、300M tok | **abl 22.3M(non-emb 9.7M)、100M tok、seq 512** | 約 31K tok/s で 1 run 55 分 |
| seed | 全変種 2 本 | **基準だけ 2 本、変種は 1 本** | seed 間のばらつきは基準 2 本で測れば足りる。変種の差がその 2 倍を超えるかで判断 |
| 重複除去あり / なし | 実施 | **省略** | v1.0 の dedup で消えたのは 1.05M 文書中 5.5K(0.5%)。100M トークンの学習で差は出ない |
| Tokenizer | 語彙 3 種 + 数字 + CJK | 同じ(5 種、**同じ文書サブセット**で bits/byte 比較) | 語彙が違うと loss/token は比較不能 |
| スケーリング | 10 / 30 / 60 / 125M | **12.8 / 22 / 40 / 101M**(既存の tiny / abl / small / base)を 100M tok で | 設定を増やさない |
| MyArchitecture | MoE / SWA / MLA から 1 つ | **MoE**(8 experts、top-2、負荷分散損失) | 最も学びが多く、活性 / 総パラメータの比較ができる |

道具:`scripts/phase11_ablation.py`(設定生成 + 順次実行、再開可能)、`myllm/evaluation/ablation_report.py`(表)、
`scripts/phase11_tokenizer_data.py`(Tokenizer 5 種と同一サブセットの .bin)。

### 1.2 統計の扱い

seed 2 本の差の半分を「ばらつき」とし、変種の差がその 2 倍を超えたら ★ を付ける。seed 2 本なので検定ではなく
目安。★ が付かない差は「この規模では判別できない」と読む(=どちらでもよい、あるいはもっと大きな規模でないと
差が出ない)。

## 2. 理論メモ

### 2.1 スケーリング則(Kaplan 2020、Hoffmann 2022)

損失はパラメータ数 N とトークン数 D のべき乗で下がる:L(N, D) ≈ E + A / N^α + B / D^β(Chinchilla の形)。
D を固定(100M)して N を 4 点変えると、L − E ∝ N^−α の直線が log-log で見える。Kaplan の相場は α ≈ 0.07
(N のみ変えたとき 0.05〜0.1)。既存の v0.2(40M、400M tok)と v1.0(101M、1.5B tok)は D が違うので
同じ直線には載らないが、L(N, D) の 2 変数フィットの追加点として使える。

compute-optimal(Hoffmann):FLOPs ≈ 6 N D のとき、最適は D ≈ 20 N トークン。v1.0 は D / N = 15 で
ほぼ Chinchilla 点。Phase 6 の判断(1.5B トークン)の後付けの根拠になる。

### 2.2 MoE(Switch Transformer、DeepSeekMoE)

MLP を E 個の小さな専門家(expert)に分け、ルータ softmax(W_r x) の上位 k 個だけ計算する。
総パラメータは E 倍近く増えるが、計算(活性パラメータ)は k 個分。
負荷分散損失(Switch):L_aux = E · Σ_e f_e · P_e(f_e = expert e に振られたトークンの割合、P_e = ルータ確率の平均)。
全 expert が均等に使われると最小(= 1)。これがないと少数の expert に偏る(rich get richer)。
実装は `myllm/model/mlx_impl/moe.py`(§5)。

## 3. アーキテクチャのアブレーション(2026-09-16、abl 22.3M、100M トークン、seq 512)

基準 = RoPE / RMSNorm / SwiGLU / GQA(kv 3)/ tied。seed 2 本の val 平均 4.1405、ばらつき ±0.0025。
表の全体は `notes/figs/ablation_architecture.md`(`ablation_report.py` の出力)。

| 変種 | params | val en | val ja | val mean | Δ | 判定 |
|---|---|---|---|---|---|---|
| baseline(seed 0 / 1) | 22.3M | 4.162 / 4.172 | 4.114 / 4.114 | 4.138 / 4.143 | — | — |
| 学習位置埋め込み | 22.5M | 4.308 | 4.251 | 4.279 | **+0.139** | RoPE が圧倒的に良い(ばらつきの 55 倍) |
| LayerNorm | 22.3M | 4.153 | 4.105 | 4.129 | −0.011 | わずかに良い(4.5 倍) |
| GELU(d_ff 4d) | 22.3M | 4.160 | 4.104 | 4.132 | −0.009 | わずかに良い(3.4 倍) |
| MHA(kv 6) | 23.2M | 4.145 | 4.099 | 4.122 | −0.019 | 良い(7.5 倍)。ただし +0.9M params、KV Cache 2 倍 |
| untied | 34.9M | 4.185 | 4.117 | 4.151 | +0.010 | 悪い。+12.6M params でも損 |

読み取り:
- **RoPE だけが決定的**。位置埋め込みの学習は 100M トークンでは追いつかない(相対位置の帰納バイアスの価値)。
- **RMSNorm と SwiGLU は「良いから」ではなく「同等で速いから」選ぶ設計**。この規模・トークン数では
  LayerNorm / GELU の方が 0.01 だけ良い。SwiGLU の利点(Shazeer 2020)は大きなモデル・長い学習で出るもので、
  22M・100M トークンでは差が逆に出ても不思議はない。差はばらつきの 3〜5 倍だが 0.01 nat(0.25%)で、
  実用上の意味は薄い。速度は RMSNorm(fast kernel)が有利(Phase 6 §7:+3〜7%)。
- **GQA の代償は測れる大きさ**(−0.019 = MHA が良い)。KV ヘッドを半分にすると KV Cache が半分になる代わりに
  loss が 0.5% 悪化。v1.0(kv 4 / heads 8)も同じ設計。推論メモリを重視するか loss を重視するかの取引で、
  100M 級の推論では KV Cache は小さい(1024 トークンで 数十 MB)ので **MHA に戻す方が合理的**。
- **tied embedding は正しい**。分けると 12.6M パラメータ増えて loss が悪化する(小規模では出力層の
  重み共有が正則化として効く。Press & Wolf 2017)。


## 4. データ・学習・Tokenizer のアブレーション

(未実行)

## 5. MyArchitecture:MoE

(未実装)

## 6. スケーリング則

(未実行)

## 7. 確定レシピと判断

(未定)

## 参考文献

- Kaplan et al. 2020, "Scaling Laws for Neural Language Models".
- Hoffmann et al. 2022, "Training Compute-Optimal Large Language Models"(Chinchilla).
- Fedus et al. 2021, "Switch Transformers".
- Dai et al. 2024, "DeepSeekMoE".
