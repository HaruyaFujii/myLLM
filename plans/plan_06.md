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

- [ ] `myllm/data/download.py`:`datasets` の streaming で FineWeb-Edu(sample-10BT)から約 1.2B トークン相当、FineWeb2 ja または 日本語 Wikipedia + CC-100 ja から約 300M トークン相当を取得。ライセンスと取得日を `data/README.md` に記録。
- [ ] `myllm/data/clean.py`:文書長、文字種比率、記号比率、行の繰り返し、ボイラープレート(cookie 文言など)のヒューリスティック。日英で閾値を分ける。除外理由の統計を出す。
- [ ] `myllm/data/dedup.py`:exact hash(文書単位)+ MinHash LSH(自作、5-gram shingle、128 hash、band/row 設定)。`datasketch` との検出率比較(対照)。
- [ ] `myllm/data/tokenize.py` を並列化(`multiprocessing`)、シャード出力。
- [ ] `myllm/data/dataset.py` に混合比率(英 0.8 / 日 0.2)と epoch 管理を追加。
- [ ] `configs/model/small.yaml`(約 30M:d_model 512、8 層、8 heads、kv 4、ctx 1024)、`configs/model/base.yaml`(約 125M:d_model 768、12 層、12 heads、kv 4、ctx 1024、SwiGLU d_ff 2048)。
- [ ] `configs/train/v0_2.yaml`、`configs/train/v1_0.yaml`。
- [ ] `scripts/plot_metrics.py`:metrics.jsonl から loss / lr / grad_norm / tok/s のグラフ。
- [ ] 長時間実行の運用:`scripts/train.py` に定期 checkpoint(例:30 分ごと)、`SIGTERM` で安全停止、`--resume` の自動検出。`tmux` または `caffeinate` での実行手順を notes に書く。
- [ ] `tests/test_dedup.py`:ほぼ同一文書を検出、無関係文書を誤検出しない。
- [ ] `tests/test_clean.py`:典型的なゴミ文書が除外される。
- [ ] `notes/phase06_pretraining.md`:データ統計(除外率、重複率、最終トークン数)、v0.2 / v1.0 の loss 曲線、perplexity(EN / JA 別)、遭遇した問題。

## 計算予算(暫定。Phase 0 のベンチから外挿。Phase 5 の実測で更新する)

前提:MLX bf16、実効 5 TFLOPS(MFU 約 6 割)。根拠は `notes/phase00_env.md` §5。

| バージョン | パラメータ | 学習トークン | 見込み tok/s(MLX bf16) | 見込み時間 |
|---|---|---|---|---|
| v0.2 | 約 30M | 300M〜500M | 約 20K | 4〜7 時間 |
| v1.0 | 約 125M | 1B〜2B | 7K〜10K | 1.2〜3.3 日 |

メモリ:125M の bf16 重み 0.25GB、fp32 master + AdamW 状態 1.5GB、活性化(batch 16 × seq 1024)数 GB。32GB で十分。300M なら勾配チェックポイントを検討。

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

- [ ] v1.0 の学習が完了し、val loss 曲線と EN / JA perplexity が notes にある。
- [ ] 学習を意図的に中断 → resume して loss が連続することを確認済み。
- [ ] `data/README.md` に全データの出典・ライセンス・統計が記録されている。
- [ ] v1.0 の checkpoint が `experiments/<日付>_v1_0/checkpoints/final/` にある。

## 次の Phase への引き継ぎ

- v1.0 を Phase 7 の評価対象、Phase 8 の SFT 初期値にする。
- v0.2 は Phase 11 のアブレーション基準モデルとして残す。

## 変更履歴

- 2026-09-04:初版。
- 2026-09-04:計算予算を Phase 0 ベンチの外挿値で暫定記入(Phase 5 で実測に置換)。
