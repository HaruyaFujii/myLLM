# Phase 09 — 選好学習(Constitution → AI ラベル → DPO)

作成日:2026-09-05(**準備段階**。コードとテストは揃っているが、実行は v1.0-Chat(Phase 8)完成後)。
コードは `configs/constitution.yaml`、`myllm/posttrain/{constitution,sample,label,dpo}.py`、`scripts/phase09_{sample,label}.py`、`configs/train/dpo_v1_0.yaml`、`tests/test_dpo.py`、`tests/test_constitution.py`。

## 1. 結果サマリ

未実行。埋める予定の表:

| モデル | Judge 勝率 vs v1.0-Chat | 平均応答長 | reward accuracy(val) | 備考 |
|---|---|---|---|---|
| v1.0-Chat | 50%(自分) | | | 参照方策 |
| v1.0-DPO(β 0.1) | | | | |

## 2. 全体の流れ

```
v1.0-Chat ──sample(N=4, T=0.8)──▶ 応答 ×4 ──Judge(Constitution)──▶ (prompt, chosen, rejected) ──DPO──▶ v1.0-DPO
                 phase09_sample.py              phase09_label.py                       train.py(data_format: preference)
```

1. **サンプリング**(`myllm/posttrain/sample.py`):同じプロンプトに temperature 0.8 で N 個の応答。seed はプロンプト・サンプル番号ごとに固定(再現できる)。
2. **AI ラベル**(`myllm/posttrain/label.py`):応答のペアを選び、Constitution を差し込んだ Judge に「どちらが原則に沿うか」を聞く。位置スワップありなら 2 回聞いて食い違いは捨てる。
3. **DPO**(`myllm/posttrain/dpo.py`):選好ペアから方策を直接学習。参照方策 = 学習開始時の v1.0-Chat。

## 3. Constitution(`configs/constitution.yaml`)

10 原則(correct、honest、on_task、language、concise、structured、harmless、respectful、math_steps、no_repetition)。**順番が優先順位**で、Judge のプロンプトにもそう書く(「earlier ones matter more」)。各原則に critique 用の問い(Constitutional AI の批評→修正)と compare 用の問い(ペア比較)を付けてある。

設計意図:
- 「正確さ」を最上位に置く。小さなモデルは間違った内容を流暢に書くので、流暢さより正しさを優先させる。
- 「簡潔さ」と「反復しない」を入れたのは、Judge の冗長性バイアス(Phase 7 §5.2)と、小さなモデルが同じ句を繰り返す癖への対策。DPO は Judge の好みをそのまま学ぶので、**Judge に長さを好ませない**ことが報酬ハッキング(応答が伸びる)の予防になる。
- `Constitution.select` / `without` で原則を足し引きして再ラベル・再学習できる。これが「性格を作る」実験(§7)。

## 4. 理論

### 4.1 Bradley-Terry と報酬モデル

人(ここでは AI)の選好を「応答に隠れた報酬 r(x, y) があり、r が高い方が選ばれやすい」とモデル化する。

    P(y_w ≻ y_l | x) = σ(r(x, y_w) − r(x, y_l))       σ(z) = 1 / (1 + e^{−z})

Phase 7 のレーティング(`rating.py`)と同じ式。RLHF はまず r をニューラルネット(報酬モデル)で学習し、
次に r を最大化するよう方策を RL(PPO)で更新する。

### 4.2 KL 制約付き RL の最適方策

方策 π を報酬で更新するとき、参照方策 π_ref から離れすぎないよう KL でペナルティを付ける:

    max_π  E_{y〜π}[ r(x, y) ] − β KL(π(·|x) ‖ π_ref(·|x))

この最適解は閉じた形で書ける(ラグランジュで解くと指数族になる):

    π*(y|x) = π_ref(y|x) exp(r(x, y) / β) / Z(x)        Z(x) = Σ_y π_ref(y|x) exp(r(x, y) / β)

Z(x) は語彙^長さ 通りの y の和なので計算できない。ここが RLHF で RL が要る理由。

### 4.3 DPO:報酬を方策で書き換える

4.2 を r について解く:

    r(x, y) = β log π*(y|x) / π_ref(y|x) + β log Z(x)

これを 4.1 に代入すると、Z(x) は y_w と y_l の差で消える:

    P(y_w ≻ y_l | x) = σ( β log π(y_w|x)/π_ref(y_w|x) − β log π(y_l|x)/π_ref(y_l|x) )

選好データの負の対数尤度を取れば損失になる(`dpo_loss`):

    L_DPO(π) = −E[ log σ( β [log π(y_w|x) − log π_ref(y_w|x)] − β [log π(y_l|x) − log π_ref(y_l|x)] ) ]

**報酬モデルも RL もなしで、教師ありの分類問題になった。** 学習するのは π だけ。π_ref は凍結。

勾配の形を見ると何をしているか分かる。m = β(Δ_w − Δ_l)(Δ = log π − log π_ref)とすると

    ∇L = −β σ(−m) [ ∇ log π(y_w|x) − ∇ log π(y_l|x) ]

- chosen の log 確率を上げ、rejected を下げる(SFT + 「負の SFT」)。
- 重み σ(−m) は「モデルが今どれだけ間違っているか」。既に chosen を強く好んでいれば(m 大)ほぼ更新しない。
- β が大きいと m がすぐ大きくなり早く止まる(参照の近くに留まる)。小さいと遠くまで動く。

### 4.4 暗黙報酬と監視する量

- 暗黙報酬 r̂(x, y) = β(log π(y|x) − log π_ref(y|x))。`reward_chosen` / `reward_rejected` はその平均。
- **reward margin** = r̂(y_w) − r̂(y_l)。学習が進めば単調に増える。**reward accuracy** = margin > 0 の割合。val でも出す。
- 学習前は π = π_ref なので margin = 0、loss = ln 2 ≈ 0.693(`tests/test_dpo.py` で確認。bf16 だと丸めで 0.688 程度)。
- よく起きる現象:`logp_chosen` **も**下がる(rejected がもっと下がるので margin は増える)。データの chosen が方策の分布から遠いと起きる。応答が壊れ始める兆候なので、生成サンプルを目視する。
- label smoothing ε(`dpo_label_smoothing`):ラベルが確率 ε で逆と見なす保守的 DPO。AI ラベルはノイズが多い(Phase 7 の Judge の位置依存、Qwen vs Claude の一致率)ので候補。

### 4.5 RLAIF と Constitutional AI

- RLAIF(Lee et al. 2023):選好ラベルを人ではなく LLM が付ける。人手ラベルとの一致率は 70〜80% 程度と報告されている。ここでは Qwen3.8-27B Judge がラベルを付け、評価は別 Judge(Claude)で行う(自己選好バイアス回避、Phase 7 §4)。
- Constitutional AI(Bai et al. 2022):(1) critique → revision で SFT データを原則に沿って書き直す(`LLMJudge.critique_revise`、`PrincipledJudge` で原則を差し込む)、(2) 原則に基づく AI 選好ラベル。本 Phase の本線は (2)。(1) は `scripts/phase09_cai_sft.py` として任意。

## 5. 実装の対応表

| 部品 | 場所 | 要点 |
|---|---|---|
| Constitution の読み込み・選択 | `posttrain/constitution.py` | `Constitution.load / select / without`、`PrincipledJudge`(Judge プロトコル準拠) |
| 原則を Judge に差し込む | `evaluation/judge/base.py` | `LLMJudge.compare(..., principles=)`、`COMPARE_WITH_PRINCIPLES_TEMPLATE` |
| サンプリング | `posttrain/sample.py` | `sample_responses`(seed 固定)、`sample_to_jsonl`(再開可) |
| ラベル付け | `posttrain/label.py` | `choose_pairs`、`label_prompt`(swap あり/なし)、`label_to_jsonl`(再開可) |
| 系列 log 確率 | `training/losses_mlx.py` | `sequence_log_prob`(logsumexp 形式、(B,) を返す) |
| DPO loss | `posttrain/dpo.py` | `dpo_loss`(loss と補助指標)、`make_dpo_loss_fn` |
| 選好データセット | `posttrain/dpo.py` | `PreferenceDataset`:x, y は (2B, T)、前半 chosen 後半 rejected。`ensure_reference` で log π_ref をキャッシュ |
| 学習ループ | `training/loop.py` | `Trainer(loss_fn=)`:loss 関数はバッチを可変長で受け、`(loss, aux)` を返せる。aux は metrics.jsonl と val に出る |
| 設定 | `training/config.py`、`configs/train/dpo_v1_0.yaml` | `data_format: preference`、`dpo_beta`、`dpo_label_smoothing`。`init_from` が参照方策 |
| エントリ | `scripts/train.py` | `preference` 分岐。init_from の重みで log π_ref を計算して `experiments/<run>/ref_logp_*.npz` に保存(--resume でも再計算しない) |

MLX メモ:`nn.value_and_grad` は loss 関数が `(スカラー, 補助出力)` のタプルを返してもよく(勾配は第 1 要素)、`mx.compile` を通しても同じ(実測で確認)。これで DPO の報酬マージンなどを追加の forward なしで記録できる。

## 6. 計算コストの見積もり

- Judge(27B、think オフ)は 1 回約 13 秒。位置スワップありは 1 ペア 2 回。
  - 10K ペア、swap あり:20K 回 ≈ **3 日**。swap なし:≈ 1.5 日。
  - Phase 7 §5.1 で測った 27B の先頭有利率は +0.5〜1 ポイントなので、ラベル付けは `--no-swap`(位置は乱数)で十分と判断してよい。評価(勝率)はスワップありのまま。
- サンプリング:100M モデルで 256 トークン × 4 応答 × 5K プロンプト = 5M トークン。KV Cache 付きで数時間。
- DPO 学習:1 ペア 2 系列 × 1024 トークン。10K ペア × 1 epoch ≈ 20M トークン ≈ 事前学習の 1/75。数十分。
- 参照 log 確率:forward のみ 20M トークン。10 分程度。キャッシュされる。

## 7. 実験計画

1. β を 0.05 / 0.1 / 0.5 で比較:参照からの乖離(KL の代わりに `logp_chosen` の変化と応答長)と Judge 勝率。
2. 原則の足し引き:`--without concise` で再ラベル → 再学習 → 応答長と勝率がどう変わるか。「性格」が原則から作れることの確認。
3. 応答長の分布(DPO 前後):長さバイアスの報酬ハッキングが起きていないか。`phase07_judge_analysis.py` の散布図をそのまま使う。
4. AI ラベル 100 件を人手でラベルし、Qwen Judge との一致率(Phase 7 の Qwen vs Claude 一致率と並べる)。

## 8. 注意・ハマった点

- 選好データの prompt が seq_len に収まらないと assistant 部分が切れて学習対象が 0 になる。`PreferenceDataset` はそのペアを落として `n_dropped` に数える。テストではこれに気づかず全ペアが落ちた(300 語彙の Tokenizer だと日本語は 1 文字 3 トークン)。
- 参照 log 確率は **更新前の重み・学習と同じ dtype** で計算する(`train.py` は `set_dtype` してから計算)。dtype が違うと学習前の loss が ln 2 からずれる。
- `Trainer.evaluate` は `val_loss/<src>` の平均だけを `val_loss` にする(補助指標は `val_<name>/<src>`)。
- Judge を `claude -p`(サブスクリプション)で回すと、5 時間の利用枠をユーザーの Claude Code と共有する(Phase 7 §5.4)。ラベル付けの本線は Qwen(無料)。

## 9. 参考文献

- Rafailov et al. 2023, "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" §4(導出)、§5(理論解析)。
- Bai et al. 2022, "Constitutional AI: Harmlessness from AI Feedback" §1〜4。
- Lee et al. 2023, "RLAIF: Scaling Reinforcement Learning from Human Feedback with AI Feedback" §3。
- Mitchell 2023, "A note on DPO with noisy preferences & relationship to IPO"(label smoothing / conservative DPO)。
- Christiano et al. 2017、Ouyang et al. 2022(RLHF)。
