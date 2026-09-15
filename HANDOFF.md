# HANDOFF — 次のセッションへの引き継ぎ

**最終更新: 2026-09-16 02:50 JST(Phase 10 の実装・実験まで完了。reasoning SFT 成功、GRPO は改善せず(負の結果)。**次はユーザー判断**:GRPO の追加実験か Phase 11 へ)。**

このファイルは、セッションがクリア・compact されても次の Claude Code が数分で作業を再開できるようにするためのもの。
ユーザーは「自律的に続けて」と指示しており、以下の承認を得ている。

## 0. まず読む順番(合計 10 分以内)

1. `CLAUDE.md` — 憲章(自動で読み込まれる)。特に §4 ブラックボックス禁止、§6 委任、§13 作業範囲と自律進行モード。
2. **このファイル**の §1〜§4。
3. `plans/README.md` — 進捗ボード。現在地の行を見る。
4. 進行中 Phase の計画:`plans/plan_06.md`(学習)、`plans/plan_07.md`(評価)。完了条件と変更履歴だけ読めばよい。
5. 直近のノート:`notes/phase06_pretraining.md`、`notes/phase05_training.md` の §1・§6・§7(結果とハマった点)。
6. `git log --oneline -15` で最後のコミットを確認。未コミットの変更は `git status --short`。
7. コードは必要になった時に読む。入口は `scripts/train.py`、`scripts/eval.py`、`scripts/generate.py`、`myllm/training/loop.py`。
8. 全体像を図で掴みたいときは `docs/architecture.html`(ブラウザで開く。Artifact としても公開済み)。ノードごとに処理・コードの場所・用語解説がある。

読まなくてよいもの:`experiments/**/metrics.jsonl`(集計は `scripts/plot_metrics.py`)、`data/`(生データ)、Phase 0〜4 のノート(必要時のみ)。

## 1. ユーザーからの承認・制約(2026-09-05)

- **長時間学習 OK**:v0.2(約 6.5 時間)と v1.0(約 2.5〜3 日)を続けて回してよい。ただしユーザーは同じ Mac で論文編集・ブラウザ(Claude / ChatGPT)・動画再生をする。**MLX のキャッシュ上限 4GB(`mlx_cache_limit_gb`)を外さない。** Ollama の 27B(約 18GB)を学習と同時に動かさない(メモリ 32GB を超える)。
- **Ollama 導入 OK**:`brew install ollama` 済み。モデルは `OLLAMA_MODELS=/Users/fh/dev/llm/data/.ollama`(プロジェクト内)。`brew services` は使っていない(自動起動させない)。
- 変わらない制約(CLAUDE.md §13):このディレクトリの外を読み書きしない。brew / global 設定の追加は都度確認。Claude API の課金(Judge)は着手前に確認。
- 「高速化できることは学習前にやる」— compile / fast kernels は済み(§7 of phase06 note)。
- **Claude Judge の実行 OK、Phase 9 の先行実装 OK**(2026-09-05 14:00)。Claude は API キーが無いので `claude -p`(サブスクリプション)経由(`--judge claude-code`)。**ユーザーの 5 時間利用枠を消費する**ので、1 回の実行は数百回までにし、上限に当たったら枠のリセットを待って再実行する(キャッシュで続きから進む)。

## 2. 現在動いているもの(再開時に必ず確認)

**新セッションで最初にやること**(この 1 行を貼れば足ります):

```
pgrep -fl "scripts/(train|eval|phase09|phase10)"; git status --short; uv run pytest -q 2>&1 | tail -2; curl -s --max-time 5 localhost:11434/api/tags | head -c 200
```

期待する状態(2026-09-16 02:50 時点):走っているジョブなし、git はクリーン、テスト 181 件 pass、Ollama に 3 モデル。
違っていたらそこから原因を追う。**Ollama が落ちていたら**下の表のコマンドで起動する。
そのうえで §3 の「次にやること」を読む(ユーザーの判断待ちの項目がある)。長いジョブを起動したら Monitor ツールで監視を張る
(セッションをまたぐと消えるので毎回張り直す)。

| ジョブ | 確認コマンド | 状態ファイル |
|---|---|---|
| v0.2 | **完了・評価済み**(val 英 3.662 / 日 3.458、Judge 勝率 vs 0.8B 2%) | `experiments/20260905_v0_2/`(checkpoints/final、eval/) |
| **v1.0 学習** | **完了**(2026-09-07 15:21 JST。55.0 時間、1.50B トークン、平均 7,714 tok/s、final val 英 3.2373 / 日 2.9632) | `experiments/20260905_v1_0/checkpoints/final`、`training_curves.png` |
| **v1.0 評価** | **完了**(2026-09-07 18:18) | `experiments/20260905_v1_0/eval/20260907_181809/`。プローブ 事実 69% / 日本語文法 64%、27B Judge で v0.2 に 54%、Qwen 0.8B に 7% |
| Judge 一致率 | **完了**(2026-09-07 19:22)。決着ペアで 104 件すべて勝者一致、全体 89.3%、κ 0.752 | `experiments/20260905_v0_2/eval/20260905_180641/judge_agreement.md`。詳細は `notes/phase07_evaluation.md` §5.4 |
| **SFT** | **完了**(2026-09-08 00:05。3 時間 18 分、val 英 1.6797 / 日 2.6144。27B Judge で base に 71%) | `experiments/20260907_sft_v1_0/checkpoints/final`、`eval/20260908_000453/`。詳細は `notes/phase08_sft.md` |
| **DPO** | **完了**(2026-09-15 19:31。19 分、val 精度 77.5%。27B Judge で SFT に 73%、繰り返し度 0.144 → 0.040) | `experiments/20260915_dpo_v1_0/checkpoints/final`、`eval/20260915_202613/`。詳細は `notes/phase09_preference.md` |
| **reasoning SFT** | **完了**(2026-09-15 23:10。40 分、val reasoning 0.046 / en_smoltalk 1.742。held-out 算術 33.8% / カウント 96.0% / 並べ替え 72.2% / logic 0%、形式 100%(logic は 0%)) | `experiments/20260915_rsft_v1_0/checkpoints/final`、`eval/20260915_231747/`。詳細は `notes/phase10_reasoning.md` §7.1 |
| **GRPO(3 本)** | **完了・改善なし**(2026-09-16)。lr 1e-6(202 step で停止、KL 0.0005)/ 5e-6(500 step、greedy held-out 51.1%)/ 2e-5(500 step、45.9%、算術が 34 → 20% に悪化)。RSFT は 50.5% | `experiments/20260915_grpo_v1_0/`、`20260915_grpo_v1_0_lr5e6/`、`20260916_grpo_v1_0_lr2e5/`(`grpo_curves.png` はここ)。各 run の `eval/` に greedy の結果、`rollouts.jsonl` に生成例。詳細は `notes/phase10_reasoning.md` §7.2 |
| GRPO 配管確認 | **完了**(短さ報酬で 40 step で応答長 37 → 12、報酬 0.99。実装は正しい。報酬ハッキングを観察) | `experiments/20260916_grpo_sanity_short/`、`configs/train/grpo_sanity_short.yaml` |
| Ollama サーバ | `curl -s localhost:11434/api/tags` | ログ `.tmp/ollama_serve.log`。落ちていたら `(OLLAMA_MODELS=$PWD/data/.ollama nohup ollama serve > .tmp/ollama_serve.log 2>&1 &)` |
| Qwen の pull | **3 モデルとも取得済み**(0.8b / 2b / 27b) | `ollama list` |
| Claude Judge(v0.2 のペア 150 件を Opus 5 で判定) | **完了**(2026-09-05 18:06、262 回・$2.23 相当) | `experiments/20260905_v0_2/eval/20260905_180641/`(judge.pairs 入り、`judge_analysis.md`、`judge_length.png`)。結果は `notes/phase07_evaluation.md` §5.4 |

学習が止まっていたら(プロセスがない・ログに Traceback):
```
(PYTHONUNBUFFERED=1 nohup caffeinate -i uv run python scripts/train.py --config configs/train/v1_0.yaml --resume experiments/20260905_v1_0 > .tmp/train_v1_0.log 2>&1 < /dev/null &)
```
`--resume` は最新 checkpoint(optimizer・データ位置・乱数込み)から続き、中断なしと同じ軌道になる。**macOS に `setsid` はない。** 上のように `(nohup ... &)` のサブシェルで起動する。`sleep` は Bash ツールで禁止されているので、待つときは Monitor ツールか背景実行の `until` ループを使う。

## 3. 次にやること:Phase 10(Reasoning、GRPO)

Phase 6〜9 は完了。モデルの系譜:

| モデル | 場所 | 要点 |
|---|---|---|
| v1.0(base) | `experiments/20260905_v1_0/checkpoints/final` | 100.7M、1.50B トークン、val 英 3.2373 / 日 2.9632 |
| v1.0-Chat(SFT) | `experiments/20260907_sft_v1_0/checkpoints/final` | base に Judge 勝率 71%。停止トークンを獲得 |
| **v1.0-DPO** | `experiments/20260915_dpo_v1_0/checkpoints/final` | **Chat に 73%。繰り返し度 0.144 → 0.040。Phase 10 の初期値かつ参照方策** |
| **v1.0-RSFT** | `experiments/20260915_rsft_v1_0/checkpoints/final` | **DPO + reasoning SFT。held-out 算術 33.8% / カウント 96.0% / 並べ替え 72.2%、形式 100%(logic は 0%)。現時点の最良 reasoning モデル** |

### 3.1 計画からの変更点(ユーザー承認済み、2026-09-15)

`plans/plan_10.md` をそのまま実装すると **12.8 日**かかる見積もりだった。2 点を変えて **1〜2 日**にする。

| 変更 | 効果 | 理由 |
|---|---|---|
| **Qwen 27B の思考蒸留をやめ、思考過程もテンプレートで生成する** | 200 時間 → ほぼゼロ | 算術・カウント・並べ替えは**自分で作った問題**なので、答えが分かるなら手順も書ける(「23+45: 3+5=8、20+40=60、よって 68」)。小型モデルに形式と手順を教える目的ならテンプレートの方が正確で一貫する。Qwen が要るのは論理タスクだけで、それも後回しでよい |
| **バッチ生成(実装済み、コミット 66f053a)** | GRPO 87 時間 → 9.5 時間 | 下記 3.2 |

### 3.2 バッチ生成(実装済み)

`myllm/inference/generate.py` の `generate_batch(model, prompt_ids, n_samples, ...)`。**同じプロンプトから n 本をまとめて生成する**(GRPO は同じ問題に G サンプルを取るのでプロンプトが同一、パディング不要)。実測(`scripts/bench_generate.py`):

| batch | tok/s | 倍率 |
|---|---|---|
| 1 | 209 | 1.0 |
| 8 | 1,075 | 5.1 |
| 32 | 3,204 | 15.3 |
| 64 | 3,588 | 17.2 |

32 で頭打ち。長さの違うプロンプトを混ぜるには左パディングと attention マスクが要る(未実装)。

### 3.3 残りの手順

- [x] **1. 検証可能タスクの生成器**(`myllm/posttrain/tasks/`、コミット bed5e91)。
      `scripts/phase10_tasks.py --n 2000` で生成済み:**学習 12,000 問**(算術・カウント・並べ替え、
      `data/processed/reasoning/train.jsonl`)、**held-out 1,600 問**(+ logic 400。`heldout.jsonl`)。
      思考過程はテンプレート。logic は学習に使わず汎化の測定用。
- [x] **2. 思考タグの形式**(`myllm/posttrain/format.py`)。`render` / `parse` / `format_reward`(1.0 / 0.5 / 0.0)。
- [x] **3. reasoning SFT**(実績 40 分、コミット 3420528)。データは `scripts/phase10_rsft_data.py`(reasoning 11,600 + Phase 8 replay 2,899)。`configs/train/rsft_v1_0.yaml` を作る:
      `init_from` = `experiments/20260915_dpo_v1_0/checkpoints/final`、`data_format: chat`。
      学習データは「問題 → `<|think|>手順<|/think|>答え`」の会話 JSONL に変換する
      (`SFTDataset` がそのまま使える。assistant 部分だけ loss)。**Phase 8 の SFT データを 20% 混ぜて忘却を防ぐ。**
- [x] **4. GRPO**(実装・テスト済み。lr 1e-6 / 5e-6 / 2e-5 で 500 step ずつ実行、**改善なし**。§2 の表と notes §7.2)。
      1 step 約 6 秒(名目 8,192 tok/step)。当初見積もり 9.5 時間は応答長を過大に見ていた(実際は平均 40 トークン)。
- [x] **5. 評価**:`scripts/eval.py --run <run> --checkpoint final --skip-perplexity --skip-tasks --reasoning data/processed/reasoning/heldout.jsonl`。
      RSFT / DPO / GRPO 2 本を測定済み。学習曲線は `scripts/phase10_plot_grpo.py`。
- [ ] **6. ユーザー判断(ここで止まっている)。** plan_10 の完了条件「v1.0-R が RSFT より改善」が未達。選択肢:
      (a) GRPO の追加実験(各約 1 時間):温度 1.3 / G=16 で mixed グループを増やす、RSFT を弱くして(1 エポック)から RL、
          3 桁算術で難易度を上げる、logic に少量 SFT して cold start を解消。notes §7.2「次にやるなら」。
      (b) 負の結果として Phase 10 を閉じ、v1.0-RSFT を Phase 11 / 12 の入力にする。
      どちらも計画からの逸脱(CLAUDE.md §13 (d))なので勝手に進めない。

GRPO の追加実験は `configs/train/grpo_v1_0_lr5e6.yaml` をコピーして `grpo_*` の項目を変えるだけ
(`grpo_reward_mode`: correct+format | correct_only | format_only | short)。

## 3b. 学んだ運用上の注意(Phase 9 で踏んだもの)

- **測りたいものはスクリプトに記録させる。** キャッシュから後付けで復元して一度誤った数字(位置依存率 33%)を報告した。実測は 20.8%。
- **学習曲線は val を固定してから描く。** サイズごとに切り直すと各点が別問題になる。`--val-ids` で固定する。
- **長時間ジョブは 1 件の失敗で落ちない作りにする。** Judge の出力が途中で切れて 1 万回の判定が 49 件目で止まった。
- **打ち切り点を先に決めない。** 学習曲線を見ながら進めて 19 時間を節約した。
- **27B(17.5GB)常駐中はユーザーの Mac が「アプリケーションメモリ不足」を出す。** 長いラベル付けは不在時に回す。

## 4a. 並行プロジェクト:プロンプト最適化プロダクト(`plans/plan_13.md`)

ユーザー承認済み(2026-09-05)。**別リポジトリ**で進める。MyLLM のモデルは使わず、Judge・レーティング・DPO の技術を転用する。
立ち上げ手順(ユーザーが新しいターミナルで実行する想定):
```
mkdir -p /Users/fh/dev/promptsmith && cd /Users/fh/dev/promptsmith && claude
```
最初のメッセージの例:
> `/Users/fh/dev/llm/plans/plan_13.md` を読んで、このディレクトリに新プロジェクト(プロンプト最適化プロダクト)を立ち上げてください。作業範囲の制約は `/Users/fh/dev/llm/CLAUDE.md` §13 と同じで、ただし `/Users/fh/dev/llm` の読み取り(Judge のコードのコピー元)は許可します。CLAUDE.md と plans/ を作り、P0(評価セット 50 件)から始めてください。Ollama はローカルで動いていて Qwen3.8-27B が使えます(`OLLAMA_MODELS=/Users/fh/dev/llm/data/.ollama`、サーバは `curl localhost:11434/api/tags` で確認)。

MyLLM 側のセッションは、このプロジェクトのファイルを触らない(別ディレクトリなので §13 により書けない)。

## 4. 未完了・保留の小さな項目

- [x] プローブタスク 4 種と v0.1 の評価結果はコミット済み(`3fe668b`)。
- [x] `notes/phase07_evaluation.md` は作成済み(設計・バイアス対策・v0.1 結果)。v0.2 / v1.0 の結果と Judge 勝率を §1 に追記する。元の予定内容:3 層評価の設計、Judge のバイアス対策、v0.1 のプローブ結果(事実 51% / 日本語文法 49% / コード 20% / 算術 5%。Qwen3.5-0.8B は 95 / 81 / 90 / 98.5%)、v0.2・v1.0 の結果、Qwen との差の分析。
- [~] Phase 7 の実験項目:位置バイアスの数値化は v0.2 で実施済み(`notes/phase07_evaluation.md` §5.1。先頭有利率 50.5〜51%)。多肢選択の長さ正規化も実施済み(§5.3。正規化で約 10 ポイント下がる。本線は sum のまま)。応答長と勝率の相関は計測基盤(`judge.pairs` の保存、`scripts/phase07_judge_analysis.py`)を作成済みで **v1.0 の評価時に自動で出る**。Qwen vs Claude の一致率は Claude 側の判定が完了(§5.4)、27B 側は v1.0 完了後(§3 の 2b)。
- [ ] `plans/plan_06.md` の完了条件チェック(v1.0 完了後)。`data/README.md` は v1.0 分まで記録済み。
- [~] Phase 8 準備(v1.0 学習中に進行):`myllm/posttrain/chat_template.py`(ChatML + loss マスク)、`sft_dataset.py`、`scripts/train.py` の `data_format: chat` / `init_from`、`configs/train/sft_v1_0.yaml` は実装済み・テスト済み。SFT データ取得は完了・検証済み(`data/raw/sft/`、4 データセット 100,805 会話、`data/README.md` 記録済み)。Qwen による合成データ(`phase08_synth.py`)は 27B が必要なので **v1.0 完了後**。SFT の本番は v1.0 完了後に `uv run python scripts/train.py --config configs/train/sft_v1_0.yaml`(約 1〜2 時間)。
- [~] Phase 9 準備(v1.0 学習中に実装済み・テスト済み):`configs/constitution.yaml`(10 原則)、`myllm/posttrain/{constitution,sample,label,dpo}.py`、`scripts/phase09_{sample,label}.py`、`configs/train/dpo_v1_0.yaml`(init_from は SFT 完了後に書き換え)、`Trainer(loss_fn=)`、`data_format: preference`。v0.1 + 0.8B Judge で sample → label → DPO → resume の一気通貫を確認。理論は `notes/phase09_preference.md`。**実行は v1.0-Chat 完成後**(プロンプト 5K の用意、27B ラベル付け 1.5〜3 日、`--no-swap` 推奨)。
- [ ] Phase 10 以降は `plans/plan_10.md` 〜 `plan_12.md` のとおり。

## 5. 数字の早見表(ノートを開かずに済むように)

| 項目 | 値 |
|---|---|
| Tokenizer | `data/tokenizer/myllm-32k.json`、語彙 32,808(BPE 32,768 + 特殊 40)、`<\|endoftext\|>` = 32768 |
| v0.1(tiny 12.8M、100M tok) | val 英 1.766 / 日 4.948、39.7K tok/s、42 分 |
| v1.0 データ | 英 FineWeb-Edu 1,080M + 日 Wikipedia 332M トークン(`data/processed/v1_0/`) |
| v0.2(small 40.4M、400M tok) | val 英 3.662 / 日 3.458、17K tok/s、6.7 時間 |
| **v1.0(base 100.7M、1.50B tok)** | val 英 3.2373 / 日 2.9632、7,714 tok/s、**55.0 時間**、ピーク 10〜11GB |
| **v1.0-Chat(SFT)** | val 英 1.6797 / 日 2.6144、3.3 時間。base に Judge 勝率 71% |
| **v1.0-DPO** | 2,450 ペア × 3 エポック、19 分。Chat に 73%、繰り返し度 0.144 → 0.040 |
| 学習スループット | 8,600 tok/s(SFT / DPO、batch 8 × seq 1024)。**batch 16 は 21GB でスワップして 300 倍遅い** |
| 生成スループット | batch 1 で 209 tok/s、batch 32 で 3,204 tok/s(`scripts/bench_generate.py`) |
| 27B Judge | 1 回 **16 秒**(think オフ)。思考モードは 45 秒程度と見込む |
| 選好データ | 2,880 ペア(`data/processed/preference/train.jsonl`)。val は `val_prompt_ids.txt` で固定 |
| テスト | `uv run pytest -q`(**181 件**、すべて pass の状態で引き継ぎ) |

## 6. 過去に踏んだ罠(同じ失敗をしない)

- Python の patch スクリプトで `assert s.count(old) == 1` が ruff の整形後に失敗する → 整形後のテキストを見て anchor を取る。失敗すると後続の書き込みが無言でスキップされる(`sampling` フィールド欠落の原因)。
- `uv run ruff format .` は Markdown 内のコードブロックも整形していた → pyproject で `*.md` を除外済み。
- サブエージェントに大量の手書きデータを一度に頼むと出力上限(64K)で失敗する → 生成できるものと手書きに分け、2 人に分担。
- `mx.compile` は `model.state` を inputs と outputs の両方に渡す(片方だけだとトレーサが残って eval が失敗)。
- cross-entropy で logits 全体を float32 に実体化するとメモリが溢れて 1/30 の速度 → logsumexp 形式(`losses_mlx.py`)。
- 背景ジョブの標準出力はバッファされる → `PYTHONUNBUFFERED=1` を付ける。進捗は `metrics.jsonl` を見れば確実。
- `claude -p` を Judge にすると、cwd の祖先の CLAUDE.md が文脈に混ざる(cwd をプロジェクト外 `/` に)。`--bare` は API キー必須、`CLAUDE_CODE_SIMPLE=1` はログインを読まない。利用枠はユーザーの Claude Code と共有(上限に当たると 429「You've hit your limit」で止まる。キャッシュが効くので枠が戻ったら同じコマンドを再実行)。
- 煙テストの後始末で `rm -rf experiments/xxx/eval/2026090[5-9]_*` とワイルドカードで消したら、既存の評価ディレクトリを巻き込んだ(git 管理下だったので `git checkout` で復旧)。**自分が作ったものだけを名前で消す。** 煙テストの出力は `--run` に本物の run を使わず、`.tmp/` 配下にコピーした run か `--out-dir` に出す。
