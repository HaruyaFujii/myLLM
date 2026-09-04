# MyLLM

## 概要

MyLLM は、既存の大規模言語モデルを調整するのではなく、**Tokenizer・Transformer・学習ループ・推論・評価・Post-training をすべてゼロから設計・実装・学習する小規模 LLM プロジェクト**です。対象パラメータ規模は 10M〜125M で、GPT 級の性能を目指さず、代わりに「なぜそのモデルがその出力をするのか自分で説明できる状態」を目指します。

このプロジェクトは、深層学習の理論と実装を統合的に理解するための学習教材です。一般的なフレームワークの「黒箱」に頼るのではなく、各コンポーネントを自分の手で実装することで、言語モデルの動作原理を深く理解します。

開発は 13 の段階(Phase 00 から Phase 12 まで)に分けられており、各 Phase で学ぶべき理論と実装に焦点を当てています。MacBook Pro M1 Max 上で PyTorch(MPS)を使った初期学習と、MLX を使った本番学習を予定しています。

## ディレクトリ構成

```
llm/
├── CLAUDE.md              # プロジェクト憲章と開発ガイドライン
├── README.md              # このファイル
├── pyproject.toml         # Python プロジェクト設定(uv)
├── Makefile               # 標準的なタスク実行
│
├── plans/                 # Phase ごとの計画と進捗ボード
│   ├── README.md          # 進捗管理
│   └── plan_00.md ~ plan_12.md
│
├── notes/                 # 学習ノート(各 Phase の理論記録)
│
├── configs/               # 設定ファイル(YAML)
│   ├── model/             # モデルアーキテクチャ設定
│   ├── train/             # 学習ハイパーパラメータ
│   └── data/              # データパイプライン設定
│
├── data/                  # データセット(git 管理外)
│   ├── raw/               # ダウンロードした生データ
│   ├── processed/         # クリーニング・トークン化済み
│   └── tokenizer/         # 学習済み Tokenizer (JSON)
│
├── myllm/                 # パッケージ本体
│   ├── autograd/          # 自作自動微分エンジン
│   ├── tokenizer/         # トークナイザ実装
│   ├── model/             # Transformer 実装(torch_ref/ 参照、mlx_impl/ 主実装)
│   ├── data/              # データローディング・前処理
│   ├── training/          # 学習ループ
│   ├── inference/         # テキスト生成
│   ├── posttrain/         # SFT / DPO / GRPO 実装
│   ├── evaluation/        # 評価メトリクス
│   └── utils/             # ヘルパー関数
│
├── scripts/               # 各 Phase のエントリポイント
│   ├── bench_hardware.py  # ハードウェア実測
│   └── phaseXX_*.py       # Phase ごとのスクリプト
│
├── experiments/           # 実験結果・チェックポイント
│   ├── README.md          # 実験記録の形式説明
│   ├── YYYYMMDD_name/     # 個別実験ディレクトリ
│   └── ...
│
└── tests/                 # ユニットテスト(pytest)
```

## セットアップ

### 前提条件

- macOS + Apple Silicon(M1 Max 32GB で開発)
- uv(Python 3.12、PyTorch、MLX は `make setup` がまとめて入れる)

### インストール手順

1. **uv のインストール**(まだなら)
   ```bash
   brew install uv
   ```

2. **依存パッケージのインストール**
   ```bash
   make setup
   ```

3. **テストの実行**
   ```bash
   make test
   ```

4. **ハードウェア実測**(M1 Max の性能確認)
   ```bash
   make bench
   ```

すべてが成功したら、セットアップは完了です。

## 使い方

Makefile に定義されたターゲットを実行します：

| ターゲット | 説明 | 利用可能 Phase |
|-----------|------|----------------|
| `make setup` | uv sync で依存パッケージをインストール | 00 |
| `make test` | pytest でテスト実行 | 00 |
| `make lint` | ruff でコード静的解析 | 00 |
| `make format` | ruff で自動フォーマット | 00 |
| `make bench` | ハードウェア性能を実測 | 00 |
| `make train CONFIG=configs/train/xxx.yaml` | モデル学習 | 05 以降 |
| `make eval RUN=experiments/xxx` | 評価実行 | 07 以降 |
| `make serve RUN=experiments/xxx` | OpenAI 互換の推論サーバ起動 | 12 |

## 進め方

1. **現在の Phase を確認**  
   `plans/README.md` の進捗ボードを確認し、今どこにいるかを把握します。

2. **Phase ごとのタスクを進める**  
   該当する `plans/plan_XX.md` を読んで、学習のゴール・実装タスク・評価基準を確認し、実装を進めます。

3. **実験を記録**  
   `make train` や `make eval` を実行する際は、必ず `experiments/` に記録を残します(形式は `experiments/README.md` を参照)。

各 Phase は前の Phase の成果物に依存するため、`plans/plan_XX.md` の「完了条件」をすべて満たしてから次に進みます。進め方の詳細なルールは `CLAUDE.md` を参照してください。
