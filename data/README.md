# data/ — データセットの記録

## 注意

このディレクトリ配下の **README.md 以外のすべてのファイルは git 管理外**(`.gitignore` で除外)です。

生データ・トークン化済みデータ・学習済み Tokenizer は、いずれも再取得・再生成できるようにスクリプト化されています。必要に応じて `scripts/` の下のダウンロード・前処理スクリプトを実行して復元してください。

## サブディレクトリ

### `raw/`

**ダウンロードした生データ**をそのまま保管します。

- 形式：テキスト、CSV、JSON など様々
- 例：`raw/char/tinyshakespeare.txt`、`raw/fineweb_edu/*.parquet`
- 管理：git 外。各 Phase のスクリプト(`scripts/phase02_data.py`、`myllm/data/download.py` など)で再取得可能

### `processed/`

**クリーニング・重複除去・トークン化済みのデータセット**を保管します。

- 形式：JSONL(テキスト・会話・選好データ)、uint16 の `.bin`(トークン ID の memmap)
- 例：`processed/tinystories/train.bin`、`processed/preference/dpo_v1.jsonl`
- 管理：git 外。`myllm/data/{clean,dedup,tokenize}.py` で再生成可能

### `tokenizer/`

**学習済み Tokenizer**(語彙とマージ規則)を 1 つの JSON で保管します。

- 形式：JSON(vocab と merges を含む自作形式。Phase 3 で定義)
- 例：`tokenizer/myllm-32k.json`
- 管理：git 外。`scripts/phase03_train_tokenizer.py` で再学習可能

## 記録テンプレート

新しいデータセットを追加するたびに、以下の表に 1 行追加してください。スクリプト実行後、サイズ・取得日などを記入します。

| データセット名 | 出典 URL | ライセンス | 取得日 | サイズ(文書数・トークン数) | 前処理 | 使用 Phase | 備考 |
|---|---|---|---|---|---|---|---|
| TinyShakespeare | https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt | Public domain (Shakespeare) | 2026-09-04 | 1,115,394 文字 / 語彙 65 | 改行を LF に統一のみ | 02 | 文字レベル LM 用 |
| 青空文庫『吾輩は猫である』(夏目漱石) | https://www.aozora.gr.jp/cards/000148/card789.html | Public domain (著作権保護期間満了、青空文庫) | 2026-09-04 | 321,138 文字 | ルビ・注記・凡例・底本情報を除去 | 02 | `myllm/data/char_corpus.py` |
| 青空文庫『坊っちゃん』(夏目漱石) | https://www.aozora.gr.jp/cards/000148/card752.html | Public domain (著作権保護期間満了、青空文庫) | 2026-09-04 | 88,997 文字 | ルビ・注記・凡例・底本情報を除去 | 02 | `myllm/data/char_corpus.py` |
| 青空文庫『銀河鉄道の夜』(宮沢賢治) | https://www.aozora.gr.jp/cards/000081/card456.html | Public domain (著作権保護期間満了、青空文庫) | 2026-09-04 | 38,916 文字 | ルビ・注記・凡例・底本情報を除去 | 02 | `myllm/data/char_corpus.py` |
| FineWeb-Edu(sample-10BT の先頭) | https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu | ODC-By 1.0 (FineWeb-Edu) | 2026-09-04 | 2,443 文書 / 11,962,712 文字 / 12.2MB | 改行 LF 統一、en 200 文字未満を除外 | 03 | Tokenizer 学習用。`myllm/data/tokenizer_corpus.py` |
| 日本語 Wikipedia(20231101.ja の先頭) | https://huggingface.co/datasets/wikimedia/wikipedia | CC BY-SA 4.0 / GFDL (Wikipedia) | 2026-09-04 | 113 文書 / 1,109,442 文字 / 3.0MB | 改行 LF 統一、ja 300 文字未満を除外 | 03 | Tokenizer 学習用。`myllm/data/tokenizer_corpus.py` |
| TinyStories(train の先頭) | https://huggingface.co/datasets/roneneldan/TinyStories | CDLA-Sharing-1.0 (TinyStories) | 2026-09-04 | 444,147 文書 / 419MB / 101.1M tokens | 改行 LF 統一、短文除外、BPE 32K で uint16 .bin 化(val 1%) | 05 | `myllm/data/pretrain_corpus.py`、`data/processed/v0_1/` |
| 日本語 Wikipedia(20231101.ja の先頭、v0.1 用) | https://huggingface.co/datasets/wikimedia/wikipedia | CC BY-SA 4.0 / GFDL (Wikipedia) | 2026-09-04 | 1,090 文書 / 25MB / 5.6M tokens | 改行 LF 統一、短文除外、BPE 32K で uint16 .bin 化(val 1%) | 05 | `myllm/data/pretrain_corpus.py`、`data/processed/v0_1/` |
| FineWeb-Edu(sample-10BT の先頭 5GB、v1.0 用) | https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu | ODC-By 1.0 (FineWeb-Edu) | 2026-09-04 | 1,050,956 文書 / 5.1GB / 1,080M tokens | clean(採用 99.5%)→ dedup(exact 3,743 / near 1,767)→ BPE 32K、val 1% | 06 | `scripts/phase06_data.py`、`data/processed/v1_0/` |
| 日本語 Wikipedia(20231101.ja 全体 1.4GB、v1.0 用) | https://huggingface.co/datasets/wikimedia/wikipedia | CC BY-SA 4.0 / GFDL (Wikipedia) | 2026-09-04 | 123,642 文書 / 1.4GB / 332M tokens | clean(採用 99.5%)→ dedup(near 1)→ BPE 32K、val 1% | 06 | `scripts/phase06_data.py`、`data/processed/v1_0/` |
| SFT: en_smoltalk | https://huggingface.co/datasets/HuggingFaceTB/smoltalk | Apache-2.0 | 2026-09-04 | 50,000 会話 / 105.0M 文字 | user/assistant 交互・最後が assistant・20〜6,000 文字に限定 | 08 | `myllm/data/sft_corpus.py`、`data/raw/sft/` |
| SFT: en_oasst2 | https://huggingface.co/datasets/OpenAssistant/oasst2 | Apache-2.0 | 2026-09-04 | 3,297 会話 / 6.5M 文字 | user/assistant 交互・最後が assistant・20〜6,000 文字に限定 | 08 | `myllm/data/sft_corpus.py`、`data/raw/sft/` |
| SFT: ja_oasst2 | https://huggingface.co/datasets/llm-jp/oasst2-33k-ja | Apache-2.0 | 2026-09-04 | 32,582 会話 / 26.0M 文字 | user/assistant 交互・最後が assistant・20〜6,000 文字に限定 | 08 | `myllm/data/sft_corpus.py`、`data/raw/sft/` |
| SFT: ja_dolly | https://huggingface.co/datasets/kunishou/databricks-dolly-15k-ja | CC-BY-SA-3.0 | 2026-09-04 | 14,926 会話 / 5.3M 文字 | user/assistant 交互・最後が assistant・20〜6,000 文字に限定 | 08 | `myllm/data/sft_corpus.py`、`data/raw/sft/` |
| 選好プロンプト(派生) | 上の SFT 4 セットから抽出 | 各元データに従う | 2026-09-05 | 5,000 件(英 3,500 / 日 1,500。smoltalk 3,274 / dolly 1,123 / oasst2 603) | 1 ターン目の user 発話のみ(system は残す)・5〜1,500 文字・重複除去・seed 0 | 09 | `scripts/phase09_prompts.py`、`data/processed/preference/prompts.jsonl`。Qwen 生成の指示は 27B が使えるようになってから追加 |

## 合成データの記録

Qwen・Claude・その他の LLM で生成したデータセットについては、以下の表に記録してください。生成元モデル・バージョン・生成プロンプト・生成日・フィルタ条件(Judge のスコア閾値など)は必須です。

| データセット名 | 生成元モデル | プロンプトのパス | 生成日 | 件数 | フィルタ条件 | 使用 Phase | 備考 |
|---|---|---|---|---|---|---|---|
| (例) sft_synth_ja_v1 | Qwen3.8-27B(Ollama) | `scripts/phase08_synth.py` 内のプロンプト | 2026-XX-XX | 5,000 | Judge score >= 7/10 | 08 | 日本語 SFT の合成データ |

## 使わないデータ

以下のようなデータセットは**使用しません**：

- **申請制・利用契約が必要**なデータセット(例：ichikara-instruction)
- **再配布が禁止**されているデータセット
- **個人情報・著作権**の扱いが不明なデータセット

必要なデータは、ライセンスと配布条件を確認した上で明示的に許可されたもののみを使用します。
