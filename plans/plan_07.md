# Phase 07 — 評価

## 目的

MyLLM の成長を数字で追える評価基盤を作る。ドメイン別 perplexity、自作プローブタスク、LLM-as-judge の 3 層で評価し、同規模の Qwen3.5-0.8B / 2B と比較する。Judge 基盤は Phase 9・10 のラベル付け・報酬にも使う。

## なぜ今これをやるか

「なんとなく賢くなった」を排除する。SFT・DPO・GRPO の効果は Judge なしでは測れないため、post-training に入る前に評価を固める。ここで初めて Ollama と Qwen を導入する。

## 理論キーワードと読むもの

- perplexity の定義と限界、ドメイン別・言語別評価。
- 尤度ベースの多肢選択評価(選択肢の log-prob 比較)、exact match、正規化。
- LLM-as-judge(Zheng et al. 2023「Judging LLM-as-a-Judge with MT-Bench」)、位置バイアス、冗長性バイアス、自己選好バイアス。
- ペア比較の集約:勝率、Bradley-Terry、Elo。
- 読むもの:Zheng et al. 2023 §3、lm-evaluation-harness の README、Bradley-Terry モデルの解説。

## 実装タスク

- [ ] Ollama を導入(`brew install ollama`)。`qwen3.8:27b`(Judge)、`qwen3.5:0.8b` と `qwen3.5:2b`(同規模比較)を pull。タグ名は導入時に `ollama.com/library` で確認。
- [x] `myllm/evaluation/perplexity.py`:held-out を EN / JA / コード(小量)で分け、perplexity と bits/byte を出す。
- [x] `myllm/evaluation/tasks/`:JSONL 形式のプローブタスクとスコアラ。`en_facts`(常識・事実 100 問、多肢選択)、`ja_grammar`(助詞・活用の穴埋め 100 問)、`arithmetic`(1〜3 桁の加減乗 200 問、exact match)、`code_completion`(Python 1 行補完 50 問)。日英で用意。
- [x] `myllm/evaluation/runner.py`:MyLLM(MLX)と Ollama モデルを同じタスクで走らせる抽象化(`LanguageModel` Protocol:`logprobs`、`generate`)。
- [x] `myllm/evaluation/judge/base.py`:`Judge` Protocol。`compare(prompt, a, b) -> Preference`、`score(prompt, response, rubric) -> Score`、`critique_revise(prompt, response, principles) -> Revised`。
- [x] `myllm/evaluation/judge/ollama.py`:Ollama の OpenAI 互換エンドポイント経由。構造化出力(JSON)を要求し、パースに失敗したら再試行。
- [x] `myllm/evaluation/judge/claude.py`:`anthropic` SDK。実装前に `claude-api` スキルを読む。`ANTHROPIC_API_KEY` 未設定なら明示的に無効化。
- [x] `myllm/evaluation/judge/cache.py`:sqlite。キーは(judge 名、モデル、プロンプト、a、b、ルーブリック)のハッシュ。
- [x] `myllm/evaluation/judge/debias.py`:位置スワップ 2 回問い合わせ、不一致は引き分け、多数決(n 回サンプル)。
- [x] `myllm/evaluation/rating.py`:Bradley-Terry / Elo で複数モデルのレーティングを計算。
- [x] `myllm/evaluation/report.py`:perplexity・タスク正答率・Judge 勝率・レーティングを 1 枚の Markdown レポートに。
- [x] `scripts/eval.py`(`make eval RUN=...`)。
- [x] `configs/eval/default.yaml`:タスク一覧、比較対象、Judge 設定。
- [x] `tests/test_judge.py`:モック Judge で位置スワップとキャッシュの動作。`tests/test_tasks.py`:スコアラの正しさ。
- [x] `notes/phase07_evaluation.md`:3 層評価の設計理由、Judge のバイアスと対策、v1.0 vs Qwen3.5-0.8B の初回比較と考察(「なぜ差があるか」)。

## 実行と確認

```
brew install ollama && ollama serve &
ollama pull qwen3.8:27b && ollama pull qwen3.5:0.8b
uv run python scripts/eval.py --run experiments/<日付>_v1_0 --config configs/eval/default.yaml
uv run pytest tests/test_judge.py tests/test_tasks.py -v
```

期待:v1.0(base)の勝率は Qwen3.5-0.8B に対して低い(数 % 〜 20% 程度)。差の要因を perplexity・タスク別正答率から分析できる状態になる。

## 実験

- 同じペアを Qwen Judge と Claude Judge(任意)で判定し、一致率を測る。
- 位置スワップなしで判定し、位置バイアスの大きさを数値化する。
- 応答の長さと Judge 勝率の相関を見る(冗長性バイアス)。

## 完了条件

- [x] `make eval` が 1 コマンドで Markdown レポートを生成する。
- [x] MyLLM v1.0 vs Qwen3.5-0.8B / 2B の勝率とレーティングが数値で出ている。
- [x] Judge のキャッシュと位置スワップがテストで保証されている。
- [x] 評価結果と考察が notes にある。

## 次の Phase への引き継ぎ

- `Judge` を Phase 8 のデータフィルタ、Phase 9 の選好ラベル、Phase 10 の補助報酬に使う。
- `report.py` を各バージョン(Chat / DPO / R)で再実行し、成長を追う。

## 変更履歴

- 2026-09-04:初版。
- 2026-09-04:先行実装(Phase 6 の学習待ちの間)。Judge は `ChatBackend`(Ollama / Claude)と `LLMJudge`(プロンプト組立と JSON 解釈)に分離。Ollama は任意の続きの log 確率を返さないため、比較対象モデルの多肢選択は記号を生成させる方式(`format_mc_prompt`)。テストは `tests/test_judge_rating.py`、`tests/test_evaluation.py` に統合。プローブタスクの問題作成(`scripts/phase07_make_tasks.py`)は sonnet に委任中。Ollama 導入・Qwen 取得・Claude 課金はユーザー確認後。
- 2026-09-05:Ollama 導入(承認済み、モデルは `data/.ollama`)。プローブタスク 450 問を作成し v0.1 を評価(事実 51% / 文法 49% / コード 20% / 算術 5%、Qwen3.5-0.8B は 95 / 81 / 90 / 98.5%)。Judge のペア比較は 27B がメモリを食うため学習の合間に実行。
- 2026-09-05:v0.2 を評価(プローブ 59 / 62 / 22 / 0%、Judge 勝率 vs 0.8B 2%、vs 2B 1%)。生成方式の多肢選択は答えの形式崩れで採点不能になる弱点あり(Qwen 2B の日本語文法 54%)。完了条件の残りは v1.0 の評価と考察。
- 2026-09-05:実験「位置バイアスの数値化」を v0.2 の判定ログから算出(先頭有利率 50.5〜51%、位置依存 3/100 ペア。報告した勝率 2% は位置依存の tie 分で、実勝利 0)。eval.py がペアごとの応答本文・両順序の判定を保存し生成 seed を固定するよう改修、`--compare-run` で MyLLM 同士を比較できるようにした。長さバイアスの集計は `scripts/phase07_judge_analysis.py`(v1.0 の評価から使う)。詳細は `notes/phase07_evaluation.md` §5。
- 2026-09-05:実験「多肢選択の長さ正規化」:トークン数で割ると事実・日本語文法が約 10 ポイント下がる(v0.2 59→48%、62→52%)。正解は誤答よりトークン数が短い(頻出語ほど BPE が短い)ため、sum 採点は「最短を選ぶ」基準線(31〜32%)の上乗せを含んでいた。本線は sum のまま、`--mc-scoring mean` を参照値として残す(notes §5.3)。
- 2026-09-05:Claude Judge を **claude -p(Claude Code のサブスクリプション)** で動かす `ClaudeCodeBackend` を追加(API キー不要。ツール無効・cwd をプロジェクト外にして CLAUDE.md の混入を防ぐ、実測 1 回 1.7 秒・$0.01 相当)。`scripts/phase07_judge_agreement.py` で保存済みペアを別 Judge で判定し直し、一致率(Cohen κ など)を出す。v0.2 のペア(vs 0.8B / 2B / v0.1、150 ペア)を Claude Opus 5 で判定(利用上限で一度中断、リセット後に完走。262 回・$2.23 相当):勝率 5% / 3% / 44%。実力の近い v0.2 vs v0.1 では位置依存 20%・先頭有利率 +3.0 ポイント・tie 60%。評価プロンプトが物語調で TinyStories 学習の v0.1 に有利という偏りを発見(notes §5.4)。27B 側の判定と一致率は v1.0 完了後。
- 2026-09-07:**Phase 7 完了。** v1.0 を評価:プローブ 事実 69% / 日本語文法 64% / コード 22% / 算術 0.5%。27B Judge のペア比較は vs Qwen 0.8B 7%、vs 2B 2%、**vs v0.2 54%(勝ち越し)**。実験 3 件すべて完了:位置バイアス(実力差が小さいと位置依存率が 4〜8% → 20% に上がることを 2 つの Judge・2 世代で再現)、長さバイアス(Spearman ±0.01、検出されず)、多肢選択の長さ正規化(sum vs mean で 10 ポイント差)。Qwen vs Claude の一致率(§5.4):**決着ペアでは 104 件すべて勝者が一致**(全体一致率 89.3%、κ 0.752)。不一致はすべて tie ↔ 決着で、勝者の逆転はゼロ。27B を学習ラベルに使う根拠。κ パラドックス(vs 2B で κ = −0.031)も観測。
