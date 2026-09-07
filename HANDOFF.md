# HANDOFF — 次のセッションへの引き継ぎ

**最終更新: 2026-09-07 19:30 JST(**Phase 6・7 完了**。v1.0 = 100.7M、1.50B トークン、val 英 3.2373 / 日 2.9632。**SFT 実行中**、1〜2 時間)。Phase 完了・長時間ジョブの開始/終了のたびに更新する。**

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

**新セッションで最初にやること**:(1) 下の表の確認コマンドで v1.0 と Ollama が生きているか見る。(2) 監視は前のセッションと一緒に消えているので張り直す:Monitor ツールで `tail -n 0 -F /Users/fh/dev/llm/.tmp/train_v1_0.log | grep -E --line-buffered "final eval|Traceback|Error|中断|signal|Killed|nan"`(persistent)。(3) 待ちの間は §5 のどれかを進める。

| ジョブ | 確認コマンド | 状態ファイル |
|---|---|---|
| v0.2 | **完了・評価済み**(val 英 3.662 / 日 3.458、Judge 勝率 vs 0.8B 2%) | `experiments/20260905_v0_2/`(checkpoints/final、eval/) |
| **v1.0 学習** | **完了**(2026-09-07 15:21 JST。55.0 時間、1.50B トークン、平均 7,714 tok/s、final val 英 3.2373 / 日 2.9632) | `experiments/20260905_v1_0/checkpoints/final`、`training_curves.png` |
| **v1.0 評価** | **完了**(2026-09-07 18:18) | `experiments/20260905_v1_0/eval/20260907_181809/`。プローブ 事実 69% / 日本語文法 64%、27B Judge で v0.2 に 54%、Qwen 0.8B に 7% |
| Judge 一致率 | **完了**(2026-09-07 19:22)。決着ペアで 104 件すべて勝者一致、全体 89.3%、κ 0.752 | `experiments/20260905_v0_2/eval/20260905_180641/judge_agreement.md`。詳細は `notes/phase07_evaluation.md` §5.4 |
| **SFT 学習**(v1.0 → v1.0-Chat、3,051 step、100M トークン) | `pgrep -fl "train.py --config configs/train/sft_v1_0"`、`tail -3 .tmp/train_sft_v1_0.log` | 2026-09-07 19:25 JST 開始、1〜2 時間。`experiments/20260907_sft_v1_0/`。止まっていたら `(PYTHONUNBUFFERED=1 nohup caffeinate -i uv run python scripts/train.py --config configs/train/sft_v1_0.yaml --resume experiments/20260907_sft_v1_0 > .tmp/train_sft_v1_0.log 2>&1 < /dev/null &)` |
| Ollama サーバ | `curl -s localhost:11434/api/tags` | ログ `.tmp/ollama_serve.log`。落ちていたら `(OLLAMA_MODELS=$PWD/data/.ollama nohup ollama serve > .tmp/ollama_serve.log 2>&1 &)` |
| Qwen の pull | **3 モデルとも取得済み**(0.8b / 2b / 27b) | `ollama list` |
| Claude Judge(v0.2 のペア 150 件を Opus 5 で判定) | **完了**(2026-09-05 18:06、262 回・$2.23 相当) | `experiments/20260905_v0_2/eval/20260905_180641/`(judge.pairs 入り、`judge_analysis.md`、`judge_length.png`)。結果は `notes/phase07_evaluation.md` §5.4 |

学習が止まっていたら(プロセスがない・ログに Traceback):
```
(PYTHONUNBUFFERED=1 nohup caffeinate -i uv run python scripts/train.py --config configs/train/v1_0.yaml --resume experiments/20260905_v1_0 > .tmp/train_v1_0.log 2>&1 < /dev/null &)
```
`--resume` は最新 checkpoint(optimizer・データ位置・乱数込み)から続き、中断なしと同じ軌道になる。**macOS に `setsid` はない。** 上のように `(nohup ... &)` のサブシェルで起動する。`sleep` は Bash ツールで禁止されているので、待つときは Monitor ツールか背景実行の `until` ループを使う。

## 3. v1.0 が終わったらやること(v0.2 では 1〜3 を実施済み。同じ手順)

1. 結果確認:`grep "final eval" .tmp/train_v1_0.log`、`uv run python scripts/plot_metrics.py experiments/20260905_v1_0`、生成 `uv run python scripts/generate.py --run experiments/20260905_v1_0 --prompt "The history of the printing press begins with" --prompt "東京は日本の"`。
2. 評価(学習が止まっている間に Judge を回す唯一の窓):
   ```
   uv run python scripts/eval.py --run experiments/20260905_v1_0 --compare qwen3.5:0.8b --compare qwen3.5:2b --compare-run experiments/20260905_v0_2 --judge ollama
   uv run python scripts/phase07_judge_analysis.py --run experiments/20260905_v1_0     # 位置・長さバイアスの集計と図(Judge は呼ばない)
   ```
   `--judge ollama` は `qwen3.8:27b`(pull 済み、17GB)で 300 ペア × 2 順序 = 600 回の判定、1 回約 13 秒なので **約 2 時間強**(v0.2 は 200 回で 52 分)。`--compare-run` の v0.2 との比較は、実力の近いペアで位置バイアスを測るためのもの(`notes/phase07_evaluation.md` §5.1)。結果は `experiments/20260905_v1_0/eval/<日時>/report.md`(Judge バイアス分析の表も含む)、`judge_analysis.md`、`judge_length.png`。**学習中は 27B を動かさない**(メモリ)。評価の前後で `curl -s localhost:11434/api/generate -d '{"model":"qwen3.8:27b","keep_alive":0}'` で降ろす。生成は seed 固定(`configs/eval/default.yaml` の `judge.seed`)なので、やり直しても同じ応答が出て Judge キャッシュが効く。
   2b. Judge の一致率(Qwen 27B vs Claude Opus 5、`notes/phase07_evaluation.md` §5.4):
   ```
   uv run python scripts/phase07_judge_agreement.py --eval experiments/20260905_v0_2/eval/20260905_180641/eval.json --judge ollama      # v0.2 のペアを 27B で(300 回、約 65 分)
   uv run python scripts/phase07_judge_agreement.py --eval experiments/20260905_v1_0/eval/<日時>/eval.json --judge claude-code            # v1.0 のペアを Claude で(600 回。利用枠に注意、2 回に分けてもよい)
   ```
3. `notes/phase06_pretraining.md` §1 の「v1.0」と `notes/phase07_evaluation.md` §1 の表に記入。`plans/plan_06.md` の完了条件をチェック、`plans/plan_07.md` の完了条件(v1.0 vs Qwen の勝率)をチェックし両 Phase を完了に。`plans/README.md` 更新。コミット・push。
4. (v1.0 は 2026-09-05 08:25 JST に起動済み。再起動が要る場合は §2 の `--resume` コマンド。)
5. v1.0 中にできること(GPU は共有、27B は不可):Phase 7 のノート `notes/phase07_evaluation.md` の執筆、Phase 8 の準備(チャットテンプレート `myllm/posttrain/chat_template.py`、SFT データ取得スクリプトの委任、`plans/plan_08.md` 参照)。**v1.0 の GPU を邪魔する重い処理はしない。** CPU の重い処理(dedup など)も tok/s を 5% 落とすので避ける。
6. v1.0 完了後:上の 1〜3 と同じ手順で評価・記録・コミット。`plans/plan_06.md` の完了条件をチェックし `plans/README.md` を更新。Phase 7 の完了条件(v1.0 vs Qwen の勝率)を満たして Phase 7 を完了にし、Phase 8 へ。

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
| v0.2 見込み | 17K tok/s、約 6.5 時間、ピークメモリ 7〜8GB |
| v1.0 見込み | 7〜8K tok/s、約 2.5〜3 日、ピーク 10〜11GB。**batch 16 は 21GB でスワップして 300 倍遅い** |
| テスト | `uv run pytest -q`(約 130 件、すべて pass の状態で引き継ぎ) |

## 6. 過去に踏んだ罠(同じ失敗をしない)

- Python の patch スクリプトで `assert s.count(old) == 1` が ruff の整形後に失敗する → 整形後のテキストを見て anchor を取る。失敗すると後続の書き込みが無言でスキップされる(`sampling` フィールド欠落の原因)。
- `uv run ruff format .` は Markdown 内のコードブロックも整形していた → pyproject で `*.md` を除外済み。
- サブエージェントに大量の手書きデータを一度に頼むと出力上限(64K)で失敗する → 生成できるものと手書きに分け、2 人に分担。
- `mx.compile` は `model.state` を inputs と outputs の両方に渡す(片方だけだとトレーサが残って eval が失敗)。
- cross-entropy で logits 全体を float32 に実体化するとメモリが溢れて 1/30 の速度 → logsumexp 形式(`losses_mlx.py`)。
- 背景ジョブの標準出力はバッファされる → `PYTHONUNBUFFERED=1` を付ける。進捗は `metrics.jsonl` を見れば確実。
- `claude -p` を Judge にすると、cwd の祖先の CLAUDE.md が文脈に混ざる(cwd をプロジェクト外 `/` に)。`--bare` は API キー必須、`CLAUDE_CODE_SIMPLE=1` はログインを読まない。利用枠はユーザーの Claude Code と共有(上限に当たると 429「You've hit your limit」で止まる。キャッシュが効くので枠が戻ったら同じコマンドを再実行)。
- 煙テストの後始末で `rm -rf experiments/xxx/eval/2026090[5-9]_*` とワイルドカードで消したら、既存の評価ディレクトリを巻き込んだ(git 管理下だったので `git checkout` で復旧)。**自分が作ったものだけを名前で消す。** 煙テストの出力は `--run` に本物の run を使わず、`.tmp/` 配下にコピーした run か `--out-dir` に出す。
