# Phase 00 — 開発環境

## 目的

M1 Max を MyLLM 開発マシンにする。uv 管理の Python プロジェクトを作り、PyTorch(MPS)と MLX の両方で GPU 演算が動くことを確認し、以降の Phase の予算見積りに使うスループットを実測する。

## なぜ今これをやるか

後の Phase で「動かない」原因が環境なのかコードなのか切り分けられるように、最初に環境を固定する。実測 tok/s がないとモデルサイズと学習トークン数の計画が立てられない。

## 理論キーワードと読むもの

- ユニファイドメモリと帯域律速:LLM 推論・学習の速度はメモリ帯域でほぼ決まる。M1 Max は 400GB/s。
- MPS(Metal Performance Shaders)バックエンドと MLX の違い:MPS は PyTorch のデバイスの一つ、MLX は遅延評価 + 関数変換型 autograd の別フレームワーク。
- 読むもの:MLX 公式ドキュメント「Quick Start」「Unified Memory」、PyTorch「MPS backend」ページ。

## 実装タスク

- [x] `uv init --python 3.12`、`pyproject.toml` に基本依存を追加:`torch`、`mlx`、`numpy`、`pyyaml`、`safetensors`、`matplotlib`、`tqdm`。dev 依存:`pytest`、`ruff`。
- [x] `git init`、`.gitignore`(`.venv/`、`__pycache__/`、`data/`、`experiments/**/checkpoints/`、`*.safetensors`、`.env`)。
- [x] 骨格ディレクトリと空 `__init__.py`:`myllm/{autograd,tokenizer,model/torch_ref,model/mlx_impl,data,training,inference,posttrain,evaluation,utils}`、`configs/{model,train,data}`、`scripts/`、`notes/`、`experiments/`、`tests/`、`data/{raw,processed,tokenizer}`。
- [x] `data/README.md`(出典・ライセンス記録用テンプレート)、`experiments/README.md`(記録形式の説明)。
- [x] `Makefile`:`setup` / `test` / `lint` / `bench` / `train` / `eval` / `serve`。
- [x] `ruff.toml` または pyproject 内設定(line-length 100、日本語コメント許可)。
- [x] `myllm/utils/seed.py`(numpy / torch / mlx の seed 一括固定)、`myllm/utils/device.py`(MPS 可否判定)、`myllm/utils/experiment.py`(`experiments/<日付>_<名前>/` 作成、config 保存、metrics.jsonl 追記)。
- [x] `scripts/bench_hardware.py`:
  - 4096×4096 行列積を fp32 / fp16(MPS)、fp32 / bf16(MLX)で計測し TFLOPS を出す。
  - メモリコピー帯域(GB/s)を計測する。
  - 小さな Transformer 風の forward + backward(d_model 512、4 層、seq 512、batch 16)を torch(MPS)と MLX で 20 ステップ回し tok/s を出す。
  - 結果を `experiments/<日付>_bench/metrics.jsonl` に保存する。
- [x] `tests/test_env.py`:torch の MPS が利用可、MLX の GPU 演算が動く、seed 固定で同じ乱数が出る。
- [x] `notes/phase00_env.md`:実測値、MPS と MLX の作法の違い、bf16 の扱い、以降の予算見積りへの反映。
- [x] `README.md`(プロジェクト概要 3 段落と `make` の使い方)。

## 実行と確認

```
make setup
make test          # 全テスト pass
make bench         # 実測値が metrics.jsonl に書かれる
uv run python -c "import torch, mlx.core as mx; print(torch.backends.mps.is_available(), mx.default_device())"
```

期待:MPS が `True`、MLX の既定デバイスが GPU。行列積は fp32 で 5〜9 TFLOPS 程度、bf16(MLX)でその 1.5〜2 倍が出るはず。

## 実験

- MLX の `mx.eval` を呼ぶタイミングを変えて、遅延評価の挙動と計測値の関係を見る。
- batch サイズを 4 / 16 / 64 と変えて tok/s の変化を見る(帯域律速か計算律速かの切り分け)。

## 完了条件

- [x] `make test` が通る。
- [x] `make bench` が動き、torch(MPS)と MLX の tok/s が `notes/phase00_env.md` に記録されている。
- [x] `git log` に初回コミットがある(コミットはユーザーの指示で行う)。
- [x] ディレクトリ骨格が CLAUDE.md §12 と一致している。

## 次の Phase への引き継ぎ

- 実測 tok/s を `plan_05.md` と `plan_06.md` の予算表更新に使う。
- `myllm/utils/experiment.py` の記録形式を全 Phase で使う。

## 変更履歴

- 2026-09-04:初版。
- 2026-09-04:完了。変更点:(1) `myllm/model/torch/`・`mlx/` はサードパーティ名と衝突する(モジュールシャドーイング)ため `torch_ref/`・`mlx_impl/` に改名。(2) `uv init` ではなく pyproject.toml を手書き。ruff 設定も pyproject 内。(3) ベンチは PyTorch と MLX を同一プロセスで続けて測ると MLX の帯域が 1/7 になったため、フレームワークごとに子プロセスで実行する構成にした。(4) 依存の実バージョン:Python 3.12.12、torch 2.14.0、mlx 0.32.2、numpy 2.5.2。
