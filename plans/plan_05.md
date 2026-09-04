# Phase 05 — MyLLM v0.1

## 目的

MLX で学習ループ(自作 AdamW、warmup + cosine、勾配累積、checkpoint / resume)を書き、TinyStories + 日本語小データで約 10M パラメータの MyLLM v0.1 を学習する。KV Cache 付きの generation で文章を生成する。

## なぜ今これをやるか

「自分で設計した Transformer が本当に言語を学習する」ことを初めて確認する Phase。ここで学習ループと生成を完成させれば、Phase 6 以降はデータとサイズを変えるだけになる。実測 tok/s で以降の計算予算を確定する。

## 理論キーワードと読むもの

- AdamW の更新式、weight decay を適用しないパラメータ(bias、norm)。
- LR スケジュール:線形 warmup + cosine decay、最小 LR。
- 勾配累積と実効バッチサイズ、勾配クリッピング。
- Chinchilla(Hoffmann et al. 2022):パラメータ数の約 20 倍のトークンが最適という目安。
- KV Cache:生成時に K/V を再計算しない仕組み、メモリ量の見積り。
- top-p(nucleus)サンプリング(Holtzman et al. 2020)。
- 読むもの:nanoGPT の `train.py`、MLX 公式「LLM inference」サンプル、Chinchilla 論文 §3。

## 実装タスク

- [x] `myllm/training/optimizer.py`:MLX で `AdamW` を自作。`mlx.optimizers.AdamW` と数ステップ一致を確認するテスト。
- [x] `myllm/training/schedule.py`:warmup + cosine、定数、線形。
- [x] `myllm/training/loop.py`:`Trainer` クラス。step、勾配累積、クリッピング、定期 eval、`metrics.jsonl` 追記、checkpoint(モデル + optimizer 状態 + step + RNG を safetensors + JSON)、resume。
- [x] `myllm/training/losses.py`:MLX 版 cross_entropy(Phase 2 の torch 版と同形)。
- [x] `myllm/data/tokenize.py`:テキスト → Phase 3 Tokenizer → uint16 の `.bin`(memmap)。文書境界に `<|endoftext|>`。
- [x] `myllm/data/dataset.py`:memmap からランダム窓を切り出す `TokenDataset`、日英ファイルの混合比率サンプリング。
- [x] `scripts/phase05_data.py`:TinyStories(`roneneldan/TinyStories`)と日本語 Wikipedia 抜粋(約 20MB)を取得・トークン化。出典を `data/README.md` に記録。
- [x] `myllm/inference/kv_cache.py`、`myllm/inference/generate.py`:KV Cache 付き生成、greedy / temperature / top-k / top-p、`<|endoftext|>` で停止。KV Cache あり・なしで出力一致のテスト。
- [x] `configs/train/v0_1.yaml`:tiny.yaml、seq 512、batch 32、grad_accum 2、lr 1e-3、warmup 200、総トークン 100M。
- [x] `scripts/train.py`(汎用エントリ、`--config` と `--resume`)、`scripts/generate.py`。
- [x] `tests/test_trainer.py`:2 ステップ学習 → checkpoint → resume → 続きの loss が中断なし実行と一致。
- [x] `notes/phase05_training.md`:AdamW の式、スケジュールの理由、実測 tok/s、メモリ使用量、Chinchilla に基づく予算表。

## 実行と確認

```
uv run python scripts/phase05_data.py
uv run python scripts/train.py --config configs/train/v0_1.yaml
uv run python scripts/generate.py --run experiments/<日付>_v0_1 --prompt "Once upon a time" --prompt "むかしむかし"
uv run pytest tests/test_trainer.py -v
```

期待:val loss が数千ステップで 2.0 前後(TinyStories は簡単な英語なので下がりやすい)。英語は文法的な短文、日本語は単語レベルでそれっぽいものが出る。10M モデルの tok/s は MLX で数万 tok/s を見込む(実測して更新)。

## 実験

- lr を 3e-4 / 1e-3 / 3e-3 で比較し、発散境界を探す。
- 日本語比率 0% / 20% / 50% で、英語 val loss と日本語 val loss のトレードオフを見る。
- `mx.fast.scaled_dot_product_attention` に置き換えたときの速度差と出力一致を確認する(CLAUDE.md §4 の手順)。
- 自作 AdamW と `mlx.optimizers.AdamW` の速度差。

## 完了条件

- [x] v0.1 が学習でき、英語の文法的な短文と簡単な日本語を生成する(サンプルを notes に貼る)。
- [x] checkpoint / resume テストが通る。
- [x] 実測 tok/s とメモリ使用量を notes に記録し、`plan_06.md` の予算表を更新する。

## 次の Phase への引き継ぎ

- `Trainer` と `TokenDataset` を Phase 6 でそのまま使う。
- 予算表に基づいて v0.2 / v1.0 の総トークン数と所要時間を確定する。

## 変更履歴

- 2026-09-04:初版。
- 2026-09-04:完了。v0.1(12.8M、100M トークン、42 分、39.7K tok/s):val loss 英 1.766(ppl 5.85)/ 日 4.948(ppl 141)。英語は TinyStories 形式の一貫した文章、日本語は体裁のみ。計画からの変更:batch 32 × accum 2 → 16 × 4(同じ実効バッチ、ピークメモリ 10.5GB → 5.4GB)、fast attention 既定 on、AdamW は fp32 マスター付き混合精度。cross-entropy を logsumexp 形式に書き直して 30 倍高速化(初版は logits 全体を float32 で実体化しメモリ溢れ)。lr 掃引 3e-4 / 1e-3 / 3e-3 / 1e-2 で 1e-3 を採用。データ取得の一般化(`hf_corpus.py`)と v0.1 コーパスは sonnet に委任しレビュー。
