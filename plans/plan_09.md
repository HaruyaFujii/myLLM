# Phase 09 — 選好学習(RLAIF / Constitutional AI)

## 目的

「どういう回答を良い回答とするか」を Constitution(原則集)として自分で書き、AI フィードバック(Qwen Judge)で選好ラベルを作り、DPO を自作して MyLLM v1.0-DPO を作る。ここで「自分の AI の性格」を作る。

## なぜ今これをやるか

ユーザーが最も興味を持っている部分。Anthropic の Constitutional AI / RLAIF を小規模に再現し、原則 → ラベル → 学習 → 評価の一巡を自分の手で回す。Phase 7 の Judge 基盤があるので、ラベル付けは無料・無制限で回せる。

## 理論キーワードと読むもの

- RLHF(Christiano et al. 2017、Ouyang et al. 2022)、報酬モデルと Bradley-Terry。
- Constitutional AI(Bai et al. 2022):critique → revision による SFT データ改善と、原則に基づく AI 選好ラベル(RLAIF)。
- RLAIF(Lee et al. 2023)、AI ラベルと人手ラベルの一致率。
- DPO(Rafailov et al. 2023):報酬モデルなしで選好を直接最適化。損失の導出、β の意味、暗黙報酬。
- RLOO(Ahmadian et al. 2024)などの軽量 RL(任意)。
- 報酬ハッキング、長さバイアス、KL 制約。
- 読むもの:Bai et al. 2022 §1〜4、Rafailov et al. 2023 §4、Lee et al. 2023 §3。

## 実装タスク

- [x] `configs/constitution.yaml`:原則を 10〜15 個、日英で書く。例:「正確でない場合は分からないと言う」「日本語の質問には日本語で答える」「簡潔さを優先し、求められたら詳しく」「有害な要求は断り、代替を示す」。各原則に critique 用と比較用の質問文を付ける。
- [x] `myllm/posttrain/constitution.py`:YAML を読み、Judge 用プロンプト(critique / revise / compare)を生成。
- [x] `myllm/posttrain/sample.py`:v1.0-Chat から各プロンプトに N=4 サンプル(temperature 0.8)を生成。プロンプトは Phase 8 の held-out と Qwen で生成した多様な指示 5K 件。
- [x] `scripts/phase09_label.py`:Qwen Judge で、原則を根拠にペア比較(位置スワップ付き)。`(prompt, chosen, rejected)` の選好データ 10K〜20K 件。ラベル理由も保存。
- [ ] `scripts/phase09_cai_sft.py`(任意):critique → revision で SFT データを改善し、SFT を 1 回追加する(CAI の第 1 段階)。
- [x] `myllm/posttrain/dpo.py`:DPO loss を自作。参照モデル(v1.0-Chat、凍結)の log-prob を事前計算してキャッシュ。β、暗黙報酬マージン、chosen / rejected の log-prob 推移をログ。
- [x] `configs/train/dpo_v1_0.yaml`(β 0.1、lr 5e-7〜5e-6、epoch 1〜2)。
- [ ] `myllm/posttrain/reward_model.py`(任意):MyLLM に線形ヘッドを付けた Bradley-Terry 報酬モデル。RLOO へ発展させる場合の土台。
- [x] `tests/test_dpo.py`:DPO loss の勾配方向(chosen の確率が上がり rejected が下がる)、参照モデル一致時に loss = ln 2。
- [~] `notes/phase09_preference.md`:Constitution の設計意図、AI ラベルの一致率(Qwen vs Claude、任意)、DPO の式と挙動、勝率の変化、観察された報酬ハッキング(長くなる等)。

## 実行と確認

```
uv run python -m myllm.posttrain.sample --run experiments/<日付>_sft_v1_0 --n 4
uv run python scripts/phase09_label.py --judge ollama --constitution configs/constitution.yaml
uv run python scripts/train.py --config configs/train/dpo_v1_0.yaml
uv run python scripts/eval.py --run experiments/<日付>_dpo_v1_0 --judge claude   # 任意。キーがなければ ollama
uv run pytest tests/test_dpo.py -v
```

期待:DPO 後の勝率(vs v1.0-Chat)が 55〜70%。**学習ラベルは Qwen、評価は Claude(任意)または別プロンプトの Qwen** で行い、同一 Judge による自己バイアスを避ける。暗黙報酬マージンが学習中に単調増加する。

## 実験

- β を 0.05 / 0.1 / 0.5 で比較し、参照モデルからの乖離と勝率の関係を見る。
- 原則を 1 つ削除・追加して再ラベルし、モデルの挙動がどう変わるかを見る(「性格」を作る実験)。
- 応答長の分布が DPO 前後でどう変わるかを見る(長さバイアス)。
- AI ラベルの一部(100 件)を自分で人手ラベルし、Qwen Judge との一致率を測る。

## 完了条件

- [x] `configs/constitution.yaml` が書かれ、ラベル付けに使われている(10 原則すべて適用。判定理由の 54% に繰り返し、77% に正確さが現れた)。
- [~] 選好データは **2,880 ペア**(目標 10K に未達)。**意図的に打ち切った**:val 430 ペアを固定して測った学習曲線が 1,200 ペアで頭打ちになり(val loss 0.587 で以降変化なし、精度 75.0 → 75.9% で停滞)、残り 19 時間のラベル付けに効果が見込めなかった。生成元・Judge・理由は記録済み。
- [x] v1.0-DPO の勝率が v1.0-Chat より改善(**73.0%**、23 勝 0 敗 27 分)。`experiments/20260915_dpo_v1_0/eval/20260915_202613/report.md`。
- [x] `tests/test_dpo.py` が通る。

## 次の Phase への引き継ぎ

- v1.0-DPO を Phase 10 の Reasoning SFT / GRPO の初期値にする。
- 選好ラベル・報酬モデルの仕組みを Phase 10 の補助報酬に流用する。

## 変更履歴

- 2026-09-04:初版。
- 2026-09-05:v1.0 学習中に準備を先行実装(ユーザー承認)。Constitution(10 原則)、`PrincipledJudge`(原則を差し込んだ Judge)、サンプリング、ラベル付け(swap あり/なし、再開可)、`sequence_log_prob`、`dpo_loss`(補助指標つき)、`PreferenceDataset`(参照 log 確率のキャッシュ)、`Trainer(loss_fn=)` の一般化、`data_format: preference`。v0.1 + 0.8B Judge で sample → label → DPO → resume の一気通貫を確認。理論は `notes/phase09_preference.md`。実行(サンプル 5K・ラベル 10K・DPO)は v1.0-Chat 完成後。ラベル付けは 27B が 1 回 13 秒なので `--no-swap` を既定候補にする(notes §6)。
- 2026-09-15:**Phase 9 完了。** v1.0-DPO が v1.0-Chat に **73.0%**(期待 55〜70% を上回る)。**繰り返し度 0.1442 → 0.0401**(Phase 8 の最大の弱点が解消)。選好データは 2,880 ペアで打ち切り(学習曲線が 1,200 で頭打ち、19 時間を節約)。ラベル付けは `--no-swap` + ラベル平滑化 0.1。詳細は `notes/phase09_preference.md`。
