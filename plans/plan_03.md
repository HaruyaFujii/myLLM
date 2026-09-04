# Phase 03 — Tokenizer

## 目的

byte-level BPE Tokenizer を自分で実装し、日英コーパスで 32K 語彙を学習する。「LLM が世界をどういう単位で見るか」を自分で決める。

## なぜ今これをやるか

Tokenizer はモデル本体より先に固定する必要がある(語彙サイズが Embedding の形を決める)。日本語は空白で区切られないため、英語向けの pre-tokenize 規則をそのまま使うと何が起きるかをここで確認しておく。チャット用の特殊トークンも今のうちに予約する。

## 理論キーワードと読むもの

- BPE(Sennrich et al. 2016)、byte-level BPE(GPT-2、Radford et al. 2019 §2.2)。
- pre-tokenization 正規表現(GPT-2 / GPT-4 の pattern)、Unicode カテゴリ、CJK の扱い。
- 語彙サイズと圧縮率(bytes/token)、語彙サイズと Embedding パラメータ数のトレードオフ。
- 代替手法:Unigram(Kudo 2018、SentencePiece)。
- 特殊トークン、`<|endoftext|>` による文書境界。
- 読むもの:Karpathy「minbpe」、tiktoken の README、SentencePiece 論文 §3。

## 実装タスク

- [x] `myllm/tokenizer/bpe.py`:`BPETokenizer` クラス。`train(texts, vocab_size)`、`encode(text) -> list[int]`、`decode(ids) -> str`、`save / load`(JSON、merges と vocab)。UTF-8 バイトを初期語彙(256)にし、任意文字列を必ず表現できるようにする。
- [x] `myllm/tokenizer/pretokenize.py`:GPT-4 系の正規表現(`regex` ライブラリ)。CJK 用の分割有無を切り替えられるようにする。
- [x] `myllm/tokenizer/special.py`:特殊トークン定義。`<|endoftext|>`、`<|pad|>`、`<|im_start|>`、`<|im_end|>`、`<|think|>`、`<|/think|>`、`<|tool_call|>`、`<|/tool_call|>`、`<|reserved_00|>`〜`<|reserved_31|>`。encode 時に特殊トークン文字列を分離して処理する。
- [x] 学習の高速化:素朴な O(n × merges) 版を書いてから、ペア頻度の増分更新版に置き換え、速度差を計測する。
- [x] `scripts/phase03_train_tokenizer.py`:日英コーパス(英 80% / 日 20%、合計 100MB 程度)で 32K 語彙を学習し `data/tokenizer/myllm-32k.json` に保存。
- [x] `scripts/phase03_analyze.py`:日英それぞれの bytes/token、語彙のうち日本語トークンの割合、頻出トークン上位を出す。HF `tokenizers` の ByteLevelBPE を同データで学習し、圧縮率と学習時間を比較(対照実験。merge の tie-break 差で完全一致はしない)。
- [x] `tests/test_tokenizer.py`:任意の UTF-8 文字列(絵文字、結合文字、日本語、改行含む)で `decode(encode(x)) == x`。特殊トークンの roundtrip。空文字列。
- [x] `notes/phase03_tokenizer.md`:BPE の学習手順、pre-tokenize が日本語で何を起こすか、語彙サイズの選び方、特殊トークン設計の理由。

## 実行と確認

```
uv run python scripts/phase03_train_tokenizer.py --vocab-size 32000
uv run python scripts/phase03_analyze.py
uv run pytest tests/test_tokenizer.py -v
```

期待:英語 4〜5 bytes/token、日本語 2〜3 bytes/token(UTF-8 で 1 文字 3 バイトなので、1 文字 1 トークン前後)。HF tokenizers と圧縮率が ±5% 以内。

## 実験

- 語彙サイズ 8K / 16K / 32K / 64K で bytes/token と、Embedding パラメータ数(vocab × d_model)を表にする。
- 日本語比率を 0% / 20% / 50% にして、日本語 bytes/token がどう変わるか見る。
- pre-tokenize 正規表現で CJK を 1 文字ずつ分割する場合と分割しない場合の比較。
- 数字を 1 桁ずつ分割する(Llama 方式)場合の算術タスクへの影響を仮説として書き、Phase 10 で検証する。

## 完了条件

- [x] `tests/test_tokenizer.py` が通る。
- [x] `data/tokenizer/myllm-32k.json` が存在し、日英の bytes/token が notes に記録されている。
- [x] 特殊トークンの ID が固定され、`special.py` に文書化されている。

## 次の Phase への引き継ぎ

- `vocab_size = 32000 + 特殊トークン数` を Phase 4 の `ModelConfig.vocab_size` に使う(uint16 に収まる)。
- チャット・思考・ツール用の特殊トークンは Phase 8・10・12 で使う。

## 変更履歴

- 2026-09-04:初版。
- 2026-09-04:完了。学習コーパスは計画の 100MB から **15MB**(FineWeb-Edu 12MB + 日本語 Wikipedia 3MB)に変更:純 Python の BPE は日本語の長いチャンクで遅く、15MB でも held-out 圧縮率が HF tokenizers と同等だったため。学習 74 秒。held-out 英 3.40 / 日 4.10 bytes/token。追加:`hf_bridge.py`(自作マージを HF tokenizers に移して ID 完全一致。Phase 5〜6 の実用実装)、`load_documents`。実験:CJK 1 文字分割は学習データで不利・held-out でわずかに有利(汎化)。本線は GPT-4 規則、Phase 11 で再検証。コーパス取得(`tokenizer_corpus.py`)は sonnet に委任しレビュー。
