# Phase 04 — Transformer

## 目的

Self-Attention と Transformer Block を PyTorch で自分で実装し、GPT-2 型から Llama/Qwen 型(RMSNorm / SwiGLU / RoPE / GQA)へ段階的に置き換える。同じものを MLX でも実装し、両者の logits が一致することをテストで保証する。

## なぜ今これをやるか

最大の山場。Attention を自分で計算できる状態にしてから、Phase 5 以降の学習に入る。MLX 版はここで作っておかないと、Phase 5 で「学習が進まない原因がモデルか学習ループか」を切り分けられない。

## 理論キーワードと読むもの

- Scaled dot-product attention、Q/K/V、causal mask、multi-head、head 次元と d_model の関係。
- 残差接続、Pre-Norm と Post-Norm、LayerNorm と RMSNorm(Zhang & Sennrich 2019)。
- 位置情報:学習位置埋め込み(GPT-2)と RoPE(Su et al. 2021)。RoPE が相対位置を内積に埋め込む仕組み。
- MLP:GELU と SwiGLU(Shazeer 2020「GLU Variants Improve Transformer」)。
- GQA(Ainslie et al. 2023)と KV Cache サイズの関係。
- 重み共有(input embedding と output head の tie)。
- 読むもの:Vaswani et al. 2017、GPT-2 論文、Llama 論文 §2.2(Touvron et al. 2023)、Jay Alammar「The Illustrated Transformer」、nanoGPT の `model.py`。

## 実装タスク

- [x] `myllm/model/config.py`:`ModelConfig` dataclass。`vocab_size, d_model, n_layers, n_heads, n_kv_heads, d_ff, max_seq_len, norm_type("layernorm"|"rmsnorm"), activation("gelu"|"swiglu"), pos_encoding("learned"|"rope"), rope_theta, tie_embeddings, dropout`。YAML 読み書き。`n_params()` 推定。
- [x] `myllm/model/torch_ref/attention.py`:単頭 → 多頭 → causal → GQA を段階的に。自作版と `F.scaled_dot_product_attention` の一致テスト。
- [x] `myllm/model/torch_ref/rope.py`:回転行列の事前計算、適用関数。「位置 m と n の内積が m−n だけに依存する」性質のテスト。
- [x] `myllm/model/torch_ref/norm.py`:`LayerNorm`、`RMSNorm`(自作)。
- [x] `myllm/model/torch_ref/mlp.py`:`GELUMLP`、`SwiGLU`。
- [x] `myllm/model/torch_ref/block.py`:Pre-Norm Transformer Block。
- [x] `myllm/model/torch_ref/model.py`:`MyLLM` 本体。config のフラグで GPT-2 型 / Llama 型を切替。`forward(input_ids | inputs_embeds)` を受けられる形にする(Phase 12 のアダプタ用 Interface)。
- [x] `myllm/model/mlx_impl/{attention,rope,norm,mlp,block,model}.py`:torch と同じファイル構成で MLX 実装。
- [x] `myllm/model/convert.py`:torch state_dict ↔ MLX パラメータ辞書の相互変換(numpy 経由、safetensors 保存)。
- [x] `tests/test_attention.py`:自作 attention と SDPA の一致、causal mask で未来を見ていないこと(未来トークンを変えても出力が変わらない)。
- [x] `tests/test_parity.py`:ランダム初期化した torch モデルの重みを MLX に移し、同じ入力で logits が atol 1e-4 で一致(fp32)。GPT-2 型 / Llama 型の両方。
- [x] `tests/test_model.py`:`n_params()` と実際のパラメータ数の一致、出力 shape。
- [x] `scripts/phase04_attention_viz.py`:小モデルの attention 重みをヒートマップに描く。
- [x] `configs/model/tiny.yaml`(約 10M:d_model 256、6 層、4 heads、kv 2、ctx 512、vocab 32K + 特殊トークン)。
- [x] `notes/phase04_transformer.md`:Attention の式と各テンソル shape の追跡、RoPE の導出、RMSNorm・SwiGLU・GQA を採用する理由、torch と MLX で書き方が違った箇所。

## 実行と確認

```
uv run pytest tests/test_attention.py tests/test_parity.py tests/test_model.py -v
uv run python scripts/phase04_attention_viz.py
```

期待:全テスト pass。`tiny.yaml` の n_params が約 10M(Embedding 32K × 256 ≈ 8.2M を含む。tie_embeddings で出力層を共有)。

## 実験

- Phase 2 の文字コーパスで GPT-2 型と Llama 型を同条件で 1000 ステップ学習し、val loss を比較する(torch、MPS)。
- head 数を 1 / 4 / 8 に変えて同じパラメータ数で比較。
- RoPE の theta を 10000 / 100000 に変え、学習長より長い系列での loss を見る(外挿性の予備実験)。

## 完了条件

- [x] `tests/test_parity.py` を含む全テストが通る。
- [x] `configs/model/tiny.yaml` が定義され、n_params が記録されている。
- [x] attention ヒートマップと考察が notes にある。
- [x] `myllm/model/torch_ref/` を凍結し、以降は参照実装として扱う旨を notes に記載。

## 次の Phase への引き継ぎ

- MLX 実装を Phase 5 の主実装にする。
- `convert.py` は将来の HF 形式エクスポートの土台。

## 変更履歴

- 2026-09-04:初版。
- 2026-09-04:完了。パリティ:3 構成で logits 差 4e-7 以内。文字コーパス(英、0.8M params、1000 步)で GPT-2 型 1.78 / Llama 型 1.61(Phase 2 MLP 1.93)。実験:heads 1/4/8 = 1.641/1.610/1.607。RoPE は学習長 64 → 評価長 128 で +0.07、学習位置埋め込みは +0.96。theta 10 倍は外挿を改善しない。tiny.yaml は 12.8M(Embedding 8.4M 込み。計画の「約 10M」は Embedding を軽く見ていた)。MLX 移植は sonnet に委任(名前一致・tie・RoPE buffer の 3 点を指示)し、パリティテストで受け入れ。`scripts/phase04_attention_viz.py` は `phase04_char_transformer.py` に統合。
