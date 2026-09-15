# Phase 10 — Reasoning

## 目的

「問題 → 思考 → 検証 → 回答」を学習させる。検証可能なタスク(算術・カウント・簡単な論理)を自作生成し、Qwen の思考過程を蒸留した reasoning SFT から始め、GRPO を自作して検証可能報酬(RLVR)で学習する。MyLLM v1.0-R を作る。

## なぜ今これをやるか

post-training の最終段階。小型モデルで RL がどう振る舞うか(報酬曲線、応答長の変化、形式の獲得)を自分の目で見る。巨大な RL は不要で、報酬が自動計算できるタスクから始める。

## 理論キーワードと読むもの

- Chain-of-Thought(Wei et al. 2022)、STaR(Zelikman et al. 2022)。
- 蒸留による reasoning SFT(DeepSeek-R1 の蒸留、s1 の少量高品質データ)。
- GRPO(Shao et al. 2024「DeepSeekMath」§4):グループ内の相対アドバンテージ、clipped 目的関数、KL ペナルティ。Dr. GRPO の長さバイアス補正。
- RLVR(Tulu 3):検証可能報酬、形式報酬。
- 報酬ハッキング、応答長の暴走、エントロピー崩壊。
- 読むもの:DeepSeekMath 論文 §4、DeepSeek-R1 論文 §2、Tulu 3 論文の RLVR 節、Wei et al. 2022。

## 実装タスク

- [x] `myllm/posttrain/tasks/`:検証可能タスク生成器。`arithmetic`(1〜3 桁の加減乗、桁上がり)、`counting`(文字数・単語数・特定文字の出現回数)、`sorting`(数列・単語の並べ替え)、`logic`(三段論法・真偽表のテンプレート)。日英両方。各タスクに `verify(answer) -> bool`。
- [x] `myllm/posttrain/format.py`:`<|think|>...<|/think|>` に思考、その後に最終回答という形式。形式チェッカと最終回答の抽出。
- [~] ~~`scripts/phase10_distill.py`~~(2026-09-15 に取りやめ。思考過程はテンプレートで生成する。下の変更履歴)。当初案:`scripts/phase10_distill.py`:Qwen3.8-27B(thinking 有効)に各タスク 2K 問を解かせ、正答したものだけ思考過程と回答を保存(rejection sampling)。日英で計 8K 件目標。
- [x] `configs/train/rsft_v1_0.yaml`(データは `scripts/phase10_rsft_data.py`):reasoning SFT(v1.0-DPO 初期値、Phase 8 の SFT データ 20% を混ぜて忘却防止)。
- [x] `myllm/posttrain/rewards.py`:`correctness`(verify)、`format`(タグの整合)、`length_penalty`(任意)、`judge_reward`(Phase 7 の Judge。開放的な問題向け、補助)。合成関数。
- [x] `myllm/posttrain/grpo.py`:GRPO を自作。グループサイズ G=8、アドバンテージ = (r − mean) / std、clipped ratio、KL(参照 = reasoning SFT モデル)、生成と学習の分離、`mx.eval` の位置に注意。
- [x] `configs/train/grpo_v1_0.yaml`(lr 1e-6、G 8、batch 16 問、KL 係数 0.01〜0.04、最大生成長 512)。
- [x] `scripts/eval.py --reasoning` に reasoning タスクの正答率(held-out 各 200 問)、平均応答長、形式遵守率を追加。
- [x] `tests/test_rewards.py`:各 verify とフォーマット判定。`tests/test_grpo.py`:アドバンテージ計算、全報酬同一時に勾配ゼロ。
- [x] `notes/phase10_reasoning.md`:GRPO の式と実装対応、報酬曲線、応答長の推移、正答率の変化、小型モデルで起きた現象(形式だけ学ぶ、長さの暴走、特定タスクへの過適合など)の考察。

## 実行と確認

```
uv run python -m myllm.posttrain.tasks.generate --n 2000 --out data/processed/reasoning/
uv run python scripts/phase10_distill.py --judge ollama --thinking
uv run python scripts/train.py --config configs/train/rsft_v1_0.yaml
uv run python scripts/train.py --config configs/train/grpo_v1_0.yaml
uv run python scripts/eval.py --run experiments/<日付>_grpo_v1_0 --tasks reasoning
uv run pytest tests/test_rewards.py tests/test_grpo.py -v
```

期待:reasoning SFT で形式遵守率が 90% 以上。GRPO で報酬平均が上昇し、held-out 正答率が SFT 比で改善(算術 1〜2 桁で顕著、3 桁は限定的)。応答長が増えすぎる場合は length_penalty か Dr. GRPO 補正を入れる。

## 実験

- G を 4 / 8 / 16 で比較し、学習の安定性と速度を見る。
- KL 係数 0 で学習し、参照からの乖離と報酬ハッキングを観察する。
- 形式報酬のみ・正答報酬のみ・両方で比較する。
- Phase 3 の仮説「数字を 1 桁ずつ分割する Tokenizer は算術に有利か」を、Tokenizer を変えた v0.2 で検証する(Phase 11 と連携)。
- 学習に使っていない `logic` タスクへの汎化を測る。

## 完了条件

- [ ] v1.0-R の reasoning タスク正答率が reasoning SFT より改善し、`report.py` に記録されている。**未達のまま Phase を閉じる(2026-09-16、ユーザー判断)**:lr 1e-6 / 5e-6 / 2e-5 と T=1.2・G=16 の 4 本で改善なし(greedy 50.5% → 51.1% / 45.9% / 45.3%)。v1.0-R は作らず、**v1.0-RSFT を Phase 11 / 12 の入力にする**。`notes/phase10_reasoning.md` §7.2。
- [x] 報酬曲線・応答長・形式遵守率のグラフが `experiments/` にある(`experiments/20260916_grpo_v1_0_lr2e5/grpo_curves.png`、`scripts/phase10_plot_grpo.py`)。
- [x] `tests/test_rewards.py`、`tests/test_grpo.py` が通る。
- [x] 「小型モデルで何が起きたか」の考察が notes にある(`notes/phase10_reasoning.md` §7.2)。

## 次の Phase への引き継ぎ

- Phase 11 のアブレーション対象に post-training レシピ(DPO β、GRPO 設定)を含める。
- Phase 12 の tool calling は `format.py` の思考タグと同じ仕組みで実装する。

## 変更履歴

- 2026-09-04:初版。
- 2026-09-15:Qwen 27B の思考蒸留(`phase10_distill.py`)を取りやめ、思考過程を問題生成器のテンプレートで作る(自作問題なので手順も書ける。蒸留は 200 時間の見積もり)。生成をバッチ化(`generate_batch`)して GRPO を 1 日以内に収める。理由と実測は HANDOFF §3 と `notes/phase10_reasoning.md` §1。
- 2026-09-16:reasoning SFT 完了(held-out 50.5%)。GRPO を lr 3 通りで 500 step ずつ回したが改善せず(2e-5 は悪化)。配管確認(短さ報酬)で実装が正しいことと報酬ハッキングを確認。完了条件の「RSFT より改善」は未達。追加実験(温度・G・難易度・logic の cold start)は各 1 時間で可能。続けるか Phase 11 へ進むかはユーザー判断。
- 2026-09-16(03:40):4 本目(温度 1.2、G=16、lr 1e-5)も greedy が劣化(45.3%)したため step 145 で停止。**Phase 10 を負の結果として完了扱いにする**(ユーザー判断:無意味と言い切れるなら閉じてよい)。成果物は v1.0-RSFT、GRPO 実装(動作確認済み)、考察。
