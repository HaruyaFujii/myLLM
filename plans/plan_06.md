# Phase 06 — Pre-training パイプライン

## 目的

Raw text → Cleaning → Deduplication → Tokenizer → Token IDs → Training batches → MyLLM のパイプラインを作り、v0.2(約 30M)で検証してから v1.0(約 125M)を 1B〜2B トークンで学習する。

## なぜ今これをやるか

「LLM を作る」感が一気に強くなる Phase。データの質がモデルの質を決めるため、ダウンロードして終わりではなく、クリーニングと重複除去を自分で書く。数日かかる学習を安全に回すための中断・再開・監視もここで固める。

## 理論キーワードと読むもの

- Web コーパスの品質フィルタ(長さ、記号比率、言語判定、繰り返し検出)。FineWeb-Edu の教育的スコアという考え方。
- 重複除去:exact hash、MinHash + LSH(Broder 1997)、n-gram shingle。
- データ混合比率と多言語のトレードオフ、curriculum。
- 学習の安定性:loss spike、勾配ノルム監視、lr と batch の関係。
- 読むもの:FineWeb / FineWeb-Edu の技術ブログ(Penedo et al. 2024)、Dolma 論文のデータ処理節、Chinchilla 論文。

## 実装タスク

- [x] `myllm/data/download.py`:`datasets` の streaming で FineWeb-Edu(sample-10BT)から約 1.2B トークン相当、FineWeb2 ja または 日本語 Wikipedia + CC-100 ja から約 300M トークン相当を取得。ライセンスと取得日を `data/README.md` に記録。
- [x] `myllm/data/clean.py`:文書長、文字種比率、記号比率、行の繰り返し、ボイラープレート(cookie 文言など)のヒューリスティック。日英で閾値を分ける。除外理由の統計を出す。
- [x] `myllm/data/dedup.py`:exact hash(文書単位)+ MinHash LSH(自作、5-gram shingle、128 hash、band/row 設定)。`datasketch` との検出率比較(対照)。
- [x] `myllm/data/tokenize.py` を並列化(`multiprocessing`)、シャード出力。
- [x] `myllm/data/dataset.py` に混合比率(英 0.8 / 日 0.2)と epoch 管理を追加。
- [x] `configs/model/small.yaml`(約 30M:d_model 512、8 層、8 heads、kv 4、ctx 1024)、`configs/model/base.yaml`(約 125M:d_model 768、12 層、12 heads、kv 4、ctx 1024、SwiGLU d_ff 2048)。
- [x] `configs/train/v0_2.yaml`、`configs/train/v1_0.yaml`。
- [x] `scripts/plot_metrics.py`:metrics.jsonl から loss / lr / grad_norm / tok/s のグラフ。
- [x] 長時間実行の運用:`scripts/train.py` に定期 checkpoint(例:30 分ごと)、`SIGTERM` で安全停止、`--resume` の自動検出。`tmux` または `caffeinate` での実行手順を notes に書く。
- [x] `tests/test_dedup.py`:ほぼ同一文書を検出、無関係文書を誤検出しない。
- [x] `tests/test_clean.py`:典型的なゴミ文書が除外される。
- [x] `notes/phase06_pretraining.md`:データ統計(除外率、重複率、最終トークン数)、v0.2 / v1.0 の loss 曲線、perplexity(EN / JA 別)、遭遇した問題。

## 計算予算(1 マイクロバッチの実測に基づく。2026-09-05)

| バージョン | パラメータ | 学習トークン | 実測 tok/s(fwd+bwd) | 見込み時間 |
|---|---|---|---|---|
| v0.2 small | 40.4M | 400M(1.41B のうち) | 17.7K(batch 8、7.3GB) | 約 7〜8 時間 |
| v1.0 base | 100.7M | 1.5B(約 1 エポック) | 8.0K(batch 8、10.8GB) | 約 2.5〜3 日 |

batch 16 は base で 21GB に達しスワップして 300 倍遅くなるため、両方 batch 8 × 累積 8。データは 1.41B トークン(英 1,080M / 日 332M)なので v1.0 は約 1 エポック。

## 実行と確認

```
uv run python -m myllm.data.download --config configs/data/v1_0.yaml
uv run python -m myllm.data.clean    --config configs/data/v1_0.yaml
uv run python -m myllm.data.dedup    --config configs/data/v1_0.yaml
uv run python -m myllm.data.tokenize --config configs/data/v1_0.yaml
uv run python scripts/train.py --config configs/train/v0_2.yaml
caffeinate -i uv run python scripts/train.py --config configs/train/v1_0.yaml
uv run python scripts/plot_metrics.py experiments/<日付>_v1_0
```

期待:v1.0 の val loss が英語で 3.0 前後、perplexity 20 前後(FineWeb-Edu 系の 125M モデルの相場)。日本語は英語より高い。

## 実験

- 重複除去あり・なしで v0.2 を学習し、val loss と生成の繰り返しを比較する。
- 日英比率 0.9/0.1 と 0.7/0.3 で v0.2 を学習し、EN / JA perplexity を比較する。
- batch サイズと lr を Chinchilla 的スケーリングに沿って変え、loss spike が出る条件を記録する。

## 完了条件

- [x] v1.0 の学習が完了し、val loss 曲線と EN / JA perplexity が notes にある。
- [x] 学習を意図的に中断 → resume して loss が連続することを確認済み。
- [x] `data/README.md` に全データの出典・ライセンス・統計が記録されている。
- [x] v1.0 の checkpoint が `experiments/<日付>_v1_0/checkpoints/final/` にある。

## 次の Phase への引き継ぎ

- v1.0 を Phase 7 の評価対象、Phase 8 の SFT 初期値にする。
- v0.2 は Phase 11 のアブレーション基準モデルとして残す。

## 変更履歴

- 2026-09-04:初版。
- 2026-09-04:計算予算を Phase 0 ベンチの外挿値で暫定記入(Phase 5 で実測に置換)。
- 2026-09-04:着手。clean / dedup(MinHash+LSH 自作)/ EpochTokenDataset(重複なし・エポック管理)/ small・base 設定 / plot_metrics / 時間ベース checkpoint を実装(`tests/test_clean_dedup.py`、`tests/test_dataset.py`)。データ源を確定:英 FineWeb-Edu sample-10BT の先頭 5GB(≈1.2B tok)、日 Wikipedia 20231101.ja 1.4GB(≈300M tok)。FineWeb2 ja / CC-100 ja は使わない(Wikipedia だけで 300M に足りるため)。テストは `test_clean.py` / `test_dedup.py` の 2 本ではなく `test_clean_dedup.py` に統合。
- 2026-09-04:計算予算を Phase 5 の実測(tiny 42K tok/s)からの外挿に更新。v0.2 約 7 時間、v1.0 約 2.3 日。
- 2026-09-05:データ完了(英 1,080M / 日 332M トークン、48 分)。download は `hf_corpus.download_specs`、tokenize は HF ブリッジのバッチ処理で十分速いので専用の並列化はしない。予算を実測に更新し batch 8 × 累積 8 に変更(base の batch 16 はスワップ)。v0.2 / v1.0 の学習開始はユーザー確認待ち。
- 2026-09-05:学習前の高速化:mx.compile + mx.fast.rms_norm / rope で small +14%、base +11%(自作版との一致テスト付き)。MLX キャッシュ上限 4GB で他アプリと共存。
- 2026-09-05:v0.2 完了(6 時間 42 分、16.6K tok/s、val 英 3.662 / 日 3.458)。評価後に v1.0 を開始。

- 2026-09-07:**Phase 6 完了。** v1.0 = base 100.7M、1.50B トークン、55.0 時間、平均 7,714 tok/s、final val 英 3.2373 / 日 2.9632(v0.2 比 −0.425 / −0.495)。速度低下なし(−1.7%)、熱警告ゼロ。checkpoint は `experiments/20260905_v1_0/checkpoints/final`。resume の同一性は `tests/test_trainer.py::test_resume_reproduces_uninterrupted_run` で保証。結果は `notes/phase06_pretraining.md` §1。
- 2026-09-17:**Phase 11 の結果で peak_lr を 6e-4 → 1.2e-3 に更新**(`configs/train/v1_0.yaml`)。100M トークンの確認実験で val −0.051。モデル設定(base.yaml)は変更なし(MHA は 100M では効かず、Norm / 活性化 / Tokenizer / 日英比率は据え置き)。再学習は保留(`plans/README.md`)。
