# CLAUDE.md — MyLLM プロジェクト憲章

## 1. プロジェクトの目的

MyLLM は、既存モデルの改造ではなく、Tokenizer・Transformer・学習ループ・推論・評価・post-training をすべて自分で設計・実装・学習する小規模 LLM である。
成果物は「動くモデル」だけでなく、「なぜそのモデルがその出力をするのかを自分で説明できる状態」。
GPT 級の性能は目指さない。M1 Max 32GB で学習できる 10M〜125M(余力があれば 300M)パラメータ級に集中し、各構成要素を自分の手で触ることを優先する。
Qwen などの既存オープンモデルは教材・比較対象・教師(Judge)として使う。MyLLM の重みに流用はしない。

## 2. 環境の事実

| 項目 | 値 |
|---|---|
| マシン | MacBook Pro M1 Max、ユニファイドメモリ 32GB、GPU 32 コア、帯域 400GB/s |
| 学習に使えるメモリ | 実質 20〜24GB(macOS に 4〜6GB 残す) |
| Python | uv 管理、Python 3.12(torch / mlx / sentencepiece / lm-eval の互換性優先) |
| フレームワーク | PyTorch(MPS)+ MLX。両方を使う(§3) |
| Judge 用ランタイム | Ollama(Phase 7 で導入)。Qwen3.8-27B を既定 Judge、Qwen3.5-0.8B / 2B を同規模比較対象に使う |
| 言語 | 日英バイリンガル、英語 7〜8 割・日本語 2〜3 割 |

M1 世代の注意:PyTorch MPS の bf16 は制限があるため fp32 または fp16 autocast を使う。MLX は bf16 が使える。

## 3. フレームワーク規約(PyTorch と MLX の並走)

- `myllm/model/torch_ref/` は **Phase 1〜4 の学習用実装** であり、Phase 4 完了後は **凍結された参照実装** になる。
- `myllm/model/mlx_impl/` は **Phase 5 以降の主実装**。学習・推論・post-training はすべて MLX で行う。
- 両者は同じ `myllm/model/config.py` の `ModelConfig` を読む。
- サブパッケージ名を `torch` / `mlx` にしないのは、`import torch` がローカルパッケージに解決される事故(モジュールシャドーイング)を避けるため。`torch_ref` = 参照実装、`mlx_impl` = 主実装。
- `tests/test_parity.py` で同じ重みを両実装にロードし、logits が一致すること(atol 1e-4 程度、fp32)を常に保証する。
- 新機能は MLX に入れる。参照が必要なときだけ torch にも足し、パリティテストを更新する。
- MLX 側の autograd は関数変換(`mx.value_and_grad`)で PyTorch と作法が違う。違いは `notes/` に必ず書き残す。

## 4. ブラックボックス禁止ルール

「学習用実装」は自分で書く。「実用実装」はライブラリを使ってよいが、**自作版との一致確認を済ませてから**置き換える。

| 自分で書く(学習用実装) | ライブラリ利用を許可(実用実装) |
|---|---|
| スカラー autograd(Phase 1、micrograd 相当) | PyTorch / MLX の autograd(Phase 1 後半以降) |
| byte-level BPE Tokenizer(train / encode / decode) | HF `tokenizers` は速度比較・正しさ検証の対照のみ |
| Attention、RoPE、RMSNorm、SwiGLU、Transformer Block | `mx.fast.scaled_dot_product_attention` は Phase 5 以降、自作版と一致確認後に使用可 |
| Cross-entropy、AdamW、LR スケジューラ(初回は自作) | 一致確認後 `mlx.optimizers` に切替可 |
| 学習ループ、勾配累積、checkpoint、resume | `safetensors` でシリアライズ |
| Generation(greedy / temperature / top-p)、KV Cache | — |
| DPO loss、GRPO loss、reward 関数 | — |
| Judge クライアント、Constitution 適用ロジック | `anthropic` SDK、Ollama HTTP API、`httpx` |
| データ前処理(クリーニング、MinHash 重複除去、memmap 化) | `datasets` はダウンロードのみ、`datasketch` は比較対照 |

禁止例:`transformers` でモデルを読み込んで終わる。既存モデルを fine-tune して MyLLM と呼ぶ。Tokenizer を外部ライブラリに丸投げする。

## 5. 進行プロトコル

ユーザーの希望:**Claude がコードを書く。ユーザーは全部自分で読み、考える。分からないときだけまとめて質問する。**

- Claude は完全に動くコードを書く。クイズ・穴埋め・「ここは書いてみてください」はしない。
- ただし「読めば理解できるコード」にする。関数は短く、1 ファイル 1 概念、マジックナンバーに名前を付ける。
- 各 Phase は次の 8 ステップで進める。
  1. 今回の目的 2. なぜそれをやるのか 3. 理論 4. 実装 5. 実行 6. 結果の確認 7. 実験 8. 次のステップ
- **Phase をまたいで先に進まない。** ユーザーの実行結果と OK を待ってから次の Phase に入る。ただしユーザーが「自律的に続けて」と指示した場合は §13 の自律進行モードに従う。
- 理論は `notes/phaseXX_<topic>.md` に書く。式、図(ASCII 可)、参考文献を添える。
- コードのコメント・docstring は **日本語**(学習目的)。識別子・ファイル名は英語。
- ユーザーの質問には省略せず答える。「なぜこの 1 行が必要か」を聞かれたら、その行を消したときに何が壊れるかまで説明する。
- 実行結果は Claude 自身でも確認する。テストが落ちたらそのまま報告する。

## 6. トークン節約と委任方針

Claude Code の会話コンテキストを節約し、主エージェント(高性能モデル)のトークンを **設計判断・理論説明・レビュー** に集中させる。あまり頭を使わない定型作業は、Agent ツールの `model` パラメータで `haiku` または `sonnet` を指定したサブエージェントに委任する。この方針は毎セッション適用する。

### 委任する作業(判断をほぼ要しない定型作業)

| 作業 | 委任先 |
|---|---|
| 複数ファイルの読み取り・要約、grep / find による調査 | `Explore` エージェント、`haiku` |
| 骨格ファイル、`__init__.py`、設定 YAML、Makefile、.gitignore などのボイラープレート生成 | `haiku` / `sonnet` |
| 既存パターンの横展開(torch 実装 → mlx 実装の機械的な移植の下書き、テスト雛形の生成) | `sonnet` |
| ruff の警告修正、docstring の日本語化、型ヒント追加、リネーム | `haiku` |
| 長いログ・`metrics.jsonl` の集計、実験結果表の整形、グラフ生成スクリプトの実行 | `haiku` |
| データセットのダウンロード実行と統計の集計、`data/README.md` への記録 | `haiku` |
| Web 調査(データセットのライセンス確認、Ollama のタグ名確認、ライブラリのバージョン確認) | `haiku` / `sonnet` |
| 大量の JSONL データの検査・フィルタ・フォーマット変換 | `haiku` |

### 主エージェントが自分で行う作業(理解・判断が本質の作業)

- アーキテクチャ、ハイパーパラメータ、データ混合比率、Constitution の設計判断。
- Attention / RoPE / BPE / AdamW / DPO / GRPO など、学習用実装(§4)の核心部分の初回実装。
- `notes/` の理論ノート執筆と、ユーザーの質問への回答。
- パリティテスト・勾配チェック・学習の発散など、原因が自明でない不具合のデバッグ。
- サブエージェントの成果物のレビューと受け入れ判断。**これは省略しない。**

### 運用ルール

- サブエージェントには、対象ファイルのパス・完了条件・出力形式を明記した **自己完結の指示** を渡す。会話全体の文脈は渡さない。
- サブエージェントの報告は主エージェントが必ず検証する(テスト実行、差分確認)。未検証のままユーザーへ伝えない。
- サブエージェントの報告や生成物をユーザーへ全件転記しない。検証した上で要点(件数・結果・問題)を 1〜3 行で伝える(ユーザー指示、2026-09-05)。
- 並列化できる調査・生成は、1 回の応答内でまとめて起動する。
- 大きなファイルは先に grep / head で範囲を絞り、必要部分だけ読む。編集済みファイルの確認目的での再読み込みはしない。
- 実験ログ・データファイルは直接 cat しない。集計スクリプトか `haiku` 委任で要点だけ取り出す。
- 同じ理論説明を会話で繰り返さない。`notes/` に書いたものは参照で済ませる。
- 委任コストが自分でやるより高い小さな作業(1 ファイルの数行修正など)は委任しない。

## 7. コード規約

- パッケージ管理は `uv`。`uv add` で依存追加、`uv run` で実行。`pip` を直接使わない。
- `ruff` で format + lint。`pytest` でテスト。型ヒント必須。
- 設定は dataclass + YAML(`configs/`)。コード中にハイパーパラメータを直書きしない。
- 乱数 seed を固定し、再現できる実験にする。
- 実験は `experiments/<YYYYMMDD>_<name>/` に保存する。中身は `config.yaml`、`metrics.jsonl`、`notes.md`、図(PNG)。checkpoint は `experiments/**/checkpoints/` に置き、git には入れない。
- 長時間学習は checkpoint から再開できることをテストしてから回す。

## 8. データとライセンス

- `data/` は `.gitignore` に入れる。生データ・トークン化済みデータ・Tokenizer 学習データは git に入れない。
- `data/README.md` に各データセットの出典 URL、ライセンス、取得日、前処理内容を記録する。
- 申請制・再配布制限のあるデータ(ichikara-instruction など)は使わない。
- 合成データ(Qwen / Claude 生成)は生成元モデルとプロンプトを記録する。

## 9. Judge / 外部 API のルール

- 既定 Judge は Ollama 上の Qwen3.8-27B。無料・無制限なので日常の評価・ラベル付けはこちら。
- Claude API は任意。`ANTHROPIC_API_KEY` 環境変数で渡す。キーをコードや設定ファイルに書かない。
- Claude API のコードを書く前に **`claude-api` スキルを読み**、モデル ID と価格を確認する。既定モデルは `claude-opus-5`(`myllm/evaluation/judge/claude.py`)。安くしたい場合の Sonnet / Haiku への変更はユーザーが決める。Claude を Judge に使う実行(課金)は §13 (c) により着手前に確認する。
- Judge の入出力は必ず sqlite にキャッシュし、同じ問い合わせを二度払わない。
- **学習用ラベルと最終評価で Judge を分ける**(例:学習は Qwen、評価は Claude)。自己バイアスを避けるため。
- 位置バイアス対策として、ペア比較は A/B を入れ替えて 2 回問い合わせる。
- Judge の生ログ(プロンプト・応答)は `experiments/` に置き、個人情報を含む場合はコミットしない。

## 10. plans/ の運用

- `plans/README.md` が進捗ボード。Phase の状態(未着手 / 進行中 / 完了)と完了日を持つ。
- 各 `plans/plan_XX.md` に「完了条件」がある。Phase 完了時にチェックを付け、README の状態を更新する。
- 計画を変えるときは plan_XX.md を直接編集し、末尾の「変更履歴」に日付と理由を書く。
- Phase 5 で実測した tok/s を基に、plan_06 の計算予算表を更新する。

## 11. コマンド早見表(Phase 0 で Makefile を作成)

```
make setup                  # uv sync、pre-commit 相当のフック
make test                   # pytest(パリティテスト含む)
make lint                   # ruff check + format
make bench                  # scripts/bench_hardware.py(MPS / MLX スループット実測)
make train CONFIG=configs/train/xxx.yaml
make eval  RUN=experiments/xxx
make serve RUN=experiments/xxx       # Phase 12 の OpenAI 互換サーバ
```

## 12. ディレクトリ構成(最終形)

```
llm/
├── CLAUDE.md  README.md  pyproject.toml  Makefile
├── plans/            # 計画と進捗(plan_00〜12.md、README.md)
├── notes/            # Phase ごとの理論ノート
├── configs/          # model/ train/ data/ constitution.yaml
├── data/             # gitignore。raw/ processed/ tokenizer/
├── myllm/
│   ├── autograd/     # Phase 1 スカラー autograd
│   ├── tokenizer/    # Phase 3 BPE
│   ├── model/        # config.py、torch_ref/(参照)、mlx_impl/(主実装)
│   ├── data/         # download / clean / dedup / tokenize / dataset
│   ├── training/     # loop / optimizer / schedule / checkpoint / logging
│   ├── inference/    # generate / sampling / kv_cache / server
│   ├── posttrain/    # sft / dpo / grpo / reward
│   ├── evaluation/   # perplexity / tasks / judge / report
│   └── utils/
├── scripts/          # 各 Phase の実行エントリ
├── experiments/      # 実行記録(checkpoint は gitignore)
└── tests/
```

## 13. 作業範囲の制約(ユーザー指示、2026-09-04)

- ファイルの読み書き・削除は **このプロジェクトディレクトリ(`/Users/fh/dev/llm`)の中だけ**。外のファイルは読まない・消さない。
- **PC を汚さない。** `brew install`、グローバルな pip / npm、シェル設定や global git 設定の変更は、ユーザーが明示的に頼んだときだけ行う。Phase 7 の Ollama 導入は着手前に確認する。
- **キャッシュと一時ファイルもプロジェクト内に置く。** `HF_HOME=./data/.hf_cache`、`MPLCONFIGDIR=./.tmp/matplotlib`、一時ファイルは `./.tmp/`(gitignore 済み)。`/tmp` やホーム直下は使わない。`myllm/utils/paths.py` の `configure_caches()` をスクリプト冒頭で呼ぶ。
- 依存追加は `uv add`(プロジェクトの `.venv` 内)のみ。
- **自律進行モード:** ユーザーが「自律的に続けて」と言った場合、Phase の完了条件を満たすごとにコミット・push して次の Phase へ進んでよい。ただし次の場合は止まって確認する。
  (a) システム変更が必要になる、(b) 数時間以上かかる学習を開始する、(c) 外部 API の課金が発生する、(d) 計画から外れる判断が必要になる。

## 14. セッション再開手順

新しいセッション(compact 後・クリア後)は、**まず `HANDOFF.md` を読む。** 読む順番・動いているジョブ・次にやることが書いてある。
HANDOFF.md は Phase 完了時と長時間ジョブの開始・終了時に必ず更新する(古い状態を引き継がせない)。
