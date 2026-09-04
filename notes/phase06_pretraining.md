# Phase 06 — Pre-training パイプラインと v0.2 / v1.0

作成日:2026-09-04(進行中)。コードは `myllm/data/{hf_corpus,pretrain_corpus,clean,dedup,tokenize,dataset}.py`、`scripts/{phase06_data,train,plot_metrics}.py`。

## 1. 結果サマリ

### データ(2026-09-04 のパイプライン実行)

| 段階 | 英語 FineWeb-Edu | 日本語 Wikipedia |
|---|---|---|
| download | 5.0GB、1,050,956 文書(約 5MB/s、17 分) | 1.4GB、123,642 文書 |
| clean | 1,045,411 採用(99.5%)。除外:bullets 0.3%、long_line 0.2%、symbols / too_long 各 0.02% | 123,070 採用(99.5%)。除外:duplicate_lines 0.2%、digits 0.1%、symbols 0.1% |
| dedup | 1,039,901 採用。exact 3,743(0.36%)+ near 1,767(0.17%)を除去。917 秒(1,120 文書/秒) | 123,069 採用。near 1 件のみ。45 秒 |
| tokenize | **1,079.9M** train / 10.8M val トークン、4.46 bytes/token、258 秒 | **332.2M** train / 3.4M val トークン、4.08 bytes/token、60 秒 |

FineWeb-Edu は配布元で品質分類器と重複除去を通っているので、自作フィルタで落ちるのは箇条書きだけの文書と改行のない長い行(表・コードの残骸)がほとんど。Wikipedia は「同じ行の繰り返し」(一覧記事のテンプレート)と数字ばかりの記事(年表・統計)が主な除外理由。どちらも除外率 0.5% で、**フィルタは「まともなコーパスでは静か」であるべき**という確認になった。

重複除去では、配布元で MinHash 済みの FineWeb-Edu からも完全一致 3,743 件・近似 1,767 件(合計 0.5%)が見つかった。先頭 5GB だけを切り出したことで、配布元の重複除去が「全体」に対して行われた閾値と自作の閾値(Jaccard 0.8、5-gram)が違うためと考えられる。Wikipedia は記事が一意なので近似重複は 1 件。

合計 **1.41B トークン**(英 0.8 : 日 0.2 の重みで 1 エポック分)。パイプライン全体は 48 分(download 17 分、clean 16 分、dedup 16 分、tokenize 5 分)。閾値の厳しさを試すのは、もっと雑な Web データ(Common Crawl 生)を使うときの話。

### 学習(v0.2 / v1.0)

(学習完了後に記入。開始はユーザー確認後)

事前の実測(1 マイクロバッチ forward + backward、bf16、fast attention、seq 1024):

| モデル | batch 8 | batch 16 |
|---|---|---|
| small 40.4M | 17.7K tok/s、ピーク 7.3GB | 18.2K tok/s、14.6GB |
| base 100.7M | 8.0K tok/s、ピーク 10.8GB | **222 tok/s、21.3GB(スワップ)** |

→ 両方 batch 8 × 累積 8(実効 65,536 トークン/ステップ)。optimizer・データ供給を含めた実速度は 8〜9 割と見込み、v0.2(400M tok)約 7〜8 時間、v1.0(1.5B tok)約 2.5〜3 日。

## 2. データパイプライン

```
HF Hub(streaming) → raw JSONL → clean → dedup → tokenize(uint16 .bin) → EpochTokenDataset
```

| 段階 | 実装 | 目的 |
|---|---|---|
| download | `hf_corpus.download_specs` | 目標バイト数に達するまで先頭から読む。全量は読まない |
| clean | `clean.py` | ゴミ文書を落とす(§3) |
| dedup | `dedup.py` | 完全一致(SHA-1)と近似重複(MinHash + LSH)を落とす(§4) |
| tokenize | `tokenize.py` | HF ブリッジで符号化し、文書境界に `<|endoftext|>`、文書単位で 1% を val に |
| dataset | `EpochTokenDataset` | 重複なく 1 周ずつ(§5) |

データ源:英語 FineWeb-Edu(sample-10BT の先頭 5GB ≈ 1.2B トークン)、日本語 Wikipedia(20231101.ja、1.4GB ≈ 300M トークン)。混合比 0.8 : 0.2。

## 3. クリーニング規則(`clean.py`)

FineWeb / Gopher / C4 で使われている規則の簡略版。各規則が何を落とすか:

| 規則 | 落とすもの |
|---|---|
| too_short / too_long | ナビゲーションの断片、ログやデータのダンプ |
| long_line | 改行のない巨大な 1 行(ミニファイされたコードなど) |
| duplicate_lines | 同じ行の繰り返し(メニュー、テンプレート) |
| bullets | ほぼ全行が箇条書き記号で始まる(リンク一覧) |
| symbols / digits / low_alpha | 記号・数字ばかり(表、座標、ID の列挙) |
| short_words / long_words(英のみ) | 平均語長が極端(記号の羅列、URL・ハッシュの列挙) |
| boilerplate | cookie・利用規約・著作権表記などの定型文が複数回 |

日本語は句読点・括弧が多く空白がないので、`low_alpha` と `symbols` の閾値を緩める(`JA_CONFIG`)。除外理由ごとの件数を集計して閾値を見直す(結果は §1 に記入)。

## 4. 重複除去(`dedup.py`)

**なぜ**:Web には同じ文章のコピーが大量にある。重複を学ぶと丸暗記と実効データ量の減少が起きる。

**MinHash**(Broder 1997):文書を 5-gram の集合 S とみなす。ハッシュ関数 h をランダムに選ぶと、min_{s∈S} h(s) が 2 文書で一致する確率は Jaccard 類似度 |A∩B|/|A∪B| に等しい。k = 128 個のハッシュで min を取り、一致した割合が Jaccard の推定値になる(`test_minhash_estimates_jaccard`:真値 0.333 に対し推定 ±0.08)。

**LSH(banding)**:128 個の署名を 16 バンド × 8 行に分け、どれかのバンドが完全一致した文書対だけを候補にする。候補になる確率は 1 − (1 − J^8)^16 で、J = 0.9 なら 0.99、J = 0.3 なら 0.001。全対比較 O(N²) がバケット参照 O(N) になる。候補には署名の一致率で Jaccard を推定し、0.8 以上なら近似重複とする(2 段階にして偽陽性を抑える)。

日本語は空白で区切れないので、単語 5-gram ではなく文字 5-gram を使う(`shingles` が自動で切り替える)。

## 5. エポック管理(`EpochTokenDataset`)

Phase 5 の `TokenDataset` は復元抽出(ランダムな開始位置)。1 エポック分を引いても、ユニークな窓の約 63%(1 − 1/e)しか見ない。データ量が学習トークン数と同程度の Phase 6 ではもったいないので、各ソースを重複しない窓に切り、エポックごとにシャッフルして順に使う。

- ソースごとに独立したカーソルとエポック番号。バッチ内のソース選択は重み(0.8 : 0.2)。日本語(300M)は英語(1.2B)より先に 2 周目に入る。
- エポックが変わるたびに窓の切り出し開始位置をずらす(毎エポック同じ境界にならないように)。
- 順序は (seed, ソース, エポック) から決定的に再生成するので、保存する状態はエポックとカーソルだけ。中断・再開しても続きから読める(`test_epoch_dataset_mixing_and_resume`)。

## 6. 長時間学習の運用

- checkpoint はステップ数(1000)と時間(30 分)の両方で保存。最新 3 つを残す。
- Ctrl-C / SIGTERM で現在のステップを終えてから保存して終了。`--resume` で optimizer 状態・データの位置・乱数まで復元し、中断なしと同じ軌道になる(`test_resume_reproduces_uninterrupted_run`)。
- 実行:`caffeinate -i uv run python scripts/train.py --config configs/train/v1_0.yaml`(スリープ抑止)。tmux 内で動かすとターミナルを閉じても続く。
- 監視:`uv run python scripts/plot_metrics.py experiments/<run>` で loss / lr / 勾配ノルム / tok/s の図。

## 7. 実験

### 学習の高速化(v0.2 / v1.0 の前に実測、1 マイクロバッチ batch 8 × 1024、bf16、fast attention)

| 構成 | small 40M | base 101M | メモリ(base) |
|---|---|---|---|
| 基準(自作 RMSNorm / RoPE) | 17.9K tok/s | 7.34K tok/s | 10.8GB |
| + `mx.compile`(forward + backward を融合) | 19.6K(+9.5%) | 8.03K(+9%) | 11.1GB |
| + `mx.fast.rms_norm` + `mx.fast.rope` | 19.3K(+8%) | 7.79K(+6%) | 10.1GB |
| **全部** | **20.5K(+14%)** | **8.16K(+11%)** | 10.3GB |

- `mx.compile` は計算グラフをトレースして要素ごとの演算(残差加算、活性化、正規化の中身)を 1 つのカーネルに融合する。効果は「小さな演算がたくさんある」ほど大きく、行列積が支配的な base では相対的に小さい。
- 融合カーネル(`mx.fast.*`)は中間配列を書き出さないのでメモリも減る(10.8 → 10.1GB)。
- **compile の落とし穴**:`nn.value_and_grad` はトレース中にモデルのパラメータをトレーサに置き換える。`model.state` を `inputs` と `outputs` の両方に渡さないと、(1) optimizer が置き換えた新しいパラメータが見えず最初の値が焼き込まれる、(2) トレーサがモデルに残って次の `mx.eval` が失敗する。`tests/test_fast_kernels.py::test_compiled_loss_and_grad_tracks_parameter_updates` と `tests/test_trainer.py::test_compiled_training_matches_uncompiled` で保証した。
- 学習中もブラウザや動画再生ができるよう、MLX のバッファキャッシュを 4GB に制限(`mlx_cache_limit_gb`)。ピーク 10〜11GB + 4GB で 15GB 以内に収まる。

(v0.2 / v1.0 の学習曲線・アブレーションは完了後に記入)

## 8. ハマった点

- **base を batch 16 × 1024 で回すとピーク 21GB になり、1 マイクロバッチ 74 秒(batch 8 の 1 秒に対して 70 倍)**。32GB のうち GPU が確保できる上限(既定でシステムメモリの約 2/3)を超えて、MLX がバッファをスワップし始めるため。tiny では 5GB で気づかなかった。**メモリはモデルサイズ × 系列長 × バッチで急に壁に当たる。新しい構成では必ず 1 マイクロバッチの実測から始める。**
- `TrainConfig.sampling` フィールドの追加パッチが、ruff の整形で変わった行を anchor にしていたため無言で失敗し、v0.2 の設定を読む段階で `unexpected keyword argument 'sampling'` になった。パッチは format 後のテキストに対して当てる、または安定した anchor(隣のフィールド)を使う。
- サブエージェントに 250 問のプローブタスクを一度に書かせたら、出力トークン上限(64K)を超えて失敗した。生成できるもの(算術・文法テンプレート)と手書きが要るもの(事実・コード)に分け、2 人に分担させて再実行。

## 9. 次の Phase へ

(記入)
