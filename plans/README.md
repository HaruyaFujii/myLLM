# MyLLM 計画一覧と進捗ボード

作成日:2026-09-04
現在地:**Phase 10 実装・実験済み(2026-09-16)。reasoning SFT は成功(held-out 50.5%)、GRPO は改善せず(負の結果、`notes/phase10_reasoning.md` §7.2)。完了条件 1 つ未達でユーザー判断待ち**(自律進行モード)。

## Phase 一覧

| Phase | 名前 | 主な成果物 | 状態 | 完了日 |
|---|---|---|---|---|
| [00](plan_00.md) | 開発環境 | uv プロジェクト、Makefile、骨格ディレクトリ、ハードウェア実測 | 完了 | 2026-09-04 |
| [01](plan_01.md) | ニューラルネットの基礎 | スカラー autograd、MLP を autograd / torch / mlx の 3 実装で学習 | 完了 | 2026-09-04 |
| [02](plan_02.md) | 文字レベル言語モデル | bigram → MLP LM、自作 softmax / cross-entropy、サンプリング | 完了 | 2026-09-04 |
| [03](plan_03.md) | Tokenizer | byte-level BPE 自作、32K 語彙、日英圧縮率 | 完了 | 2026-09-04 |
| [04](plan_04.md) | Transformer | GPT-2 型 → Llama/Qwen 型、torch と mlx の両実装とパリティテスト | 完了 | 2026-09-04 |
| [05](plan_05.md) | MyLLM v0.1 | MLX 学習ループ、10M モデル学習、KV Cache 付き生成 | 完了 | 2026-09-04 |
| [06](plan_06.md) | Pre-training パイプライン | データ処理、v0.2(40M)→ v1.0(100.7M)学習 | 完了 | 2026-09-07 |
| [07](plan_07.md) | 評価 | perplexity、プローブタスク、Judge 基盤、対 Qwen 比較 | 完了 | 2026-09-07 |
| [08](plan_08.md) | Instruction Tuning | チャットテンプレート、SFT、v1.0-Chat | 完了 | 2026-09-08 |
| [09](plan_09.md) | 選好学習(RLAIF) | Constitution、AI 選好ラベル、DPO 自作 | 完了 | 2026-09-15 |
| [10](plan_10.md) | Reasoning | 検証可能タスク、CoT 蒸留、GRPO 自作 | 未着手 | — |
| [11](plan_11.md) | 自分だけのレシピ | アブレーション、簡易スケーリング則、MyArchitecture | 未着手 | — |
| [12](plan_12.md) | 拡張性 | OpenAI 互換サーバ、tool calling、RAG、量子化、アダプタ Interface | 未着手 | — |

状態は 未着手 / 進行中 / 完了 の 3 値。完了時は各 plan の「完了条件」をすべてチェックしてから更新する。

## 依存関係

```
00 環境
 └→ 01 NN基礎 ──→ 02 文字LM ──→ 03 Tokenizer ──→ 04 Transformer(torch→mlx)
                                                        │
                                                        ↓
                                                  05 MyLLM v0.1(MLX)
                                                        │
                                                        ↓
                                                  06 Pre-training v1.0
                                                        │
                                                        ↓
                                                  07 評価 + Judge 基盤 ←── Ollama / Qwen 導入
                                                        │
                                                        ↓
                                                  08 SFT(v1.0-Chat)
                                                        │
                                                        ↓
                                                  09 選好学習(DPO / RLAIF)
                                                        │
                                                        ↓
                                                  10 Reasoning(GRPO / RLVR)
                                                        │
                                          ┌─────────────┴─────────────┐
                                          ↓                           ↓
                                  11 自分だけのレシピ           12 拡張性
                                  (06 に戻って再学習可)
```

- 07 の Judge 基盤は 09・10 の報酬・ラベルにも使う。
- 11 の結果で v1.0 のレシピを変える場合は 06 → 08 → 09 → 10 を再実行する。
- 12 は 08 以降なら並行して始められる(サーバ・量子化は base モデルでも動く)。

## 全体のモデルロードマップ

| バージョン | パラメータ | 学習トークン | Phase | 役割 |
|---|---|---|---|---|
| v0.1 | 約 10M | 50M〜100M | 05 | 自作 Transformer が言語を学ぶことの確認 |
| v0.2 | 約 30M | 300M〜500M | 06 | パイプラインと評価の確立 |
| v1.0 | **100.7M(実績)** | **1.50B(実績)** | 06 | 本番ベース。08〜10 の土台。val 英 3.237 / 日 2.963 |
| v1.0-Chat | 同 | +100M(SFT) | 08 | チャットモデル。base に Judge 勝率 71% |
| v1.0-DPO | 同 | +2,880 ペアの選好学習 | 09 | v1.0-Chat に Judge 勝率 73%。繰り返し度 0.144 → 0.040 |
| v1.0-R | 同 | +Reasoning | 10 | 思考してから答えるモデル |
| v1.5(任意) | 約 300M | 3B〜5B | 06/11 | 余力があれば |

## 発展(本線とは別)

| Phase | 名前 | 要点 | 状態 |
|---|---|---|---|
| [13](plan_13.md) | プロンプト最適化プロダクト | 有料 LLM に投げる前にローカル Qwen でプロンプトを仕上げる道具。**別リポジトリで実装**。MyLLM からは Judge・レーティング・DPO の技術を持っていく(モデルは使わない) | 計画のみ |

## 変更履歴

- 2026-09-04:初版作成。
- 2026-09-04:Phase 0 完了。実測値は `notes/phase00_env.md`。
- 2026-09-04:Phase 1 完了。3 実装の勾配一致を確認(`notes/phase01_backprop.md`)。
- 2026-09-04:Phase 2 完了。英語 MLP val 1.93(bigram 2.48)、日英混在 2.50(2.99)。`notes/phase02_charlm.md`。
- 2026-09-04:Phase 3 完了。32K BPE、held-out 英 3.40 / 日 4.10 bytes/token、HF 変換で ID 完全一致。`notes/phase03_tokenizer.md`。
- 2026-09-04:Phase 4 完了。torch↔MLX パリティ 4e-7。文字コーパスで Llama 型 val 1.61(GPT-2 型 1.78、Phase 2 MLP 1.93)。`notes/phase04_transformer.md`。
- 2026-09-04:Phase 6 の長時間学習を待つ間に Phase 7 の外部依存のない部分(Judge 抽象・キャッシュ・位置スワップ・Bradley-Terry・perplexity・タスク形式・runner・eval スクリプト・Ollama / Claude バックエンド)を先行実装。Ollama 導入と Claude 課金はユーザー確認待ち。
- 2026-09-04:Phase 5 完了。v0.1 = 12.8M、100M トークン、val 英 1.766 / 日 4.948。`notes/phase05_training.md`。
- 2026-09-05:ユーザー承認により v0.2 学習開始、Ollama 導入(モデルは `data/.ollama` に配置)。学習前に compile / fast kernels で +11〜14% 高速化。
- 2026-09-05:発展計画 `plan_13.md`(プロンプト最適化プロダクト)を追加。別リポジトリで進める判断。
- 2026-09-05:v0.2 完了(val 英 3.662 / 日 3.458、Judge 勝率 vs Qwen 0.8B 2%)。v1.0(100.7M、1.5B tok)学習開始。Phase 7 の実験(位置バイアスの数値化、長さバイアスの計測基盤)を v1.0 待ちの間に実施。
- 2026-09-05:ユーザー承認により、v1.0 待ちの間に Phase 9 の外部依存のない部分(Constitution 適用、サンプリング、AI ラベル付け、DPO、選好データセット、Trainer の loss 一般化)を先行実装。Claude Judge は `claude -p`(サブスクリプション)経由に。
- 2026-09-07:**Phase 6 完了**(v1.0 = 100.7M、1.50B トークン、55.0 時間、val 英 3.2373 / 日 2.9632)。**Phase 7 完了**(プローブ 事実 69% / 日本語文法 64%、27B Judge で v0.2 に 54% 勝ち越し、Qwen 0.8B に 7%。バイアス実験 3 件すべて完了)。次は Phase 8(SFT)。
- 2026-09-08:**Phase 8 完了**(v1.0-Chat、27B Judge で base に 71%、日本語 78%)。停止トークンを獲得。繰り返しが最大の弱点で Phase 9 の主対象。次は Phase 9(実装済み、実行はラベル付け 1.5〜3 日のためユーザー確認後)。
- 2026-09-15:**Phase 9 完了**(v1.0-DPO、Judge 勝率 73% vs v1.0-Chat、繰り返し度 0.144 → 0.040)。Constitution の原則 → AI ラベル → DPO → 挙動変化の一巡が成立。選好データは学習曲線が頭打ちした 2,880 ペアで打ち切り。次は Phase 10。
- 2026-09-16:**Phase 10 実験まで完了**(v1.0-RSFT:算術 34% / カウント 96% / 並べ替え 72%、形式 100%。GRPO 3 本は改善なし)。GRPO 実装は短さ報酬で動作確認済み(報酬ハッキングも観察)。完了条件「RSFT より改善」は未達。
