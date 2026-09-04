# Phase 08 — Instruction Tuning

## 目的

MyLLM v1.0(base)をチャット形式のデータで SFT し、MyLLM v1.0-Chat を作る。チャットテンプレート、assistant トークンのみの loss マスク、packing を自分で実装する。

## なぜ今これをやるか

ここで初めて「ChatGPT のような会話モデル」になる。Phase 9・10 の選好学習・Reasoning は SFT モデルを起点にするため、データ形式と loss マスクの正しさをここで固める。

## 理論キーワードと読むもの

- Instruction tuning(FLAN、Wei et al. 2021)、InstructGPT の SFT 段階(Ouyang et al. 2022 §3.5)。
- Self-Instruct(Wang et al. 2022)と合成データ、蒸留。
- チャットテンプレート(ChatML)、system / user / assistant の役割、loss マスク。
- packing と attention の分離、学習効率。
- 過学習と epoch 数、SFT でのカタストロフィック・フォゲッティング。
- 読むもの:InstructGPT 論文 §3、Tulu 3 論文のデータ節(Lambert et al. 2024)、SmolTalk のデータカード。

## 実装タスク

- [ ] `myllm/posttrain/chat_template.py`:Phase 3 の特殊トークンで ChatML 形式を組む。`render(messages) -> str`、`tokenize_with_mask(messages) -> (ids, loss_mask)`。assistant 部分のみ loss_mask = 1。
- [ ] `myllm/posttrain/sft_dataset.py`:JSONL(messages 形式)を読み、トークン化、packing(複数会話を 1 系列に詰め、文書境界で attention をリセットするか、まずは padding 方式で始める)。
- [ ] `myllm/posttrain/sft.py`:`Trainer` を継承し、loss マスクを適用。lr 小(1e-5〜5e-5)、epoch 2〜3。
- [ ] `scripts/phase08_data.py`:英語は SmolTalk(HuggingFaceTB)から 50K 会話、OASST2 から 10K。日本語は `llm-jp/oasst2-33k-ja` と `kunishou/databricks-dolly-15k-ja`。ライセンスを `data/README.md` に記録。
- [ ] `scripts/phase08_synth.py`:Qwen3.8-27B(Ollama)で Self-Instruct 風に日英の指示と応答を生成(各 5K)。Phase 7 の Judge で品質スコアの低いものを除外。生成プロンプトとモデルを記録。
- [ ] `configs/train/sft_v1_0.yaml`。
- [ ] `myllm/inference/chat.py`:対話 CLI(`scripts/chat.py`)。テンプレートを適用し `<|im_end|>` で停止。
- [ ] `tests/test_chat_template.py`:render → tokenize → decode の roundtrip、loss_mask が assistant 部分だけ 1。
- [ ] `notes/phase08_sft.md`:SFT の目的と限界、loss マスクの理由、データ構成、SFT 前後の評価比較。

## 実行と確認

```
uv run python scripts/phase08_data.py
uv run python scripts/phase08_synth.py --n 5000 --lang ja --judge ollama
uv run python scripts/train.py --config configs/train/sft_v1_0.yaml
uv run python scripts/chat.py --run experiments/<日付>_sft_v1_0
uv run python scripts/eval.py --run experiments/<日付>_sft_v1_0
```

期待:「日本の首都は?」に「東京です」のような形式で答える。Judge 勝率(vs base、チャット形式プロンプト)が明確に改善。プローブタスクの正答率は base と同等以上。

## 実験

- 英語のみ SFT と日英 SFT で、日本語プロンプトへの応答品質を比較する。
- epoch 1 / 3 / 5 で val loss と Judge 勝率を比較し、過学習の兆候を見る。
- 合成データあり・なしで比較する。
- loss マスクを外して(user 部分も学習)何が起きるかを見る。

## 完了条件

- [ ] v1.0-Chat がチャット形式で応答する。
- [ ] Judge 勝率が base より改善し、`report.py` に記録されている。
- [ ] `tests/test_chat_template.py` が通る。

## 次の Phase への引き継ぎ

- v1.0-Chat を Phase 9 の DPO 初期値・参照モデルにする。
- 合成データ生成スクリプトを Phase 9・10 で流用する。

## 変更履歴

- 2026-09-04:初版。
