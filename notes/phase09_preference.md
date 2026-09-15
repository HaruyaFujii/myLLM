# Phase 09 — 選好学習(Constitution → AI ラベル → DPO)

作成日:2026-09-05(**準備段階**。コードとテストは揃っているが、実行は v1.0-Chat(Phase 8)完成後)。
コードは `configs/constitution.yaml`、`myllm/posttrain/{constitution,sample,label,dpo}.py`、`scripts/phase09_{sample,label}.py`、`configs/train/dpo_v1_0.yaml`、`tests/test_dpo.py`、`tests/test_constitution.py`。

## 1. 結果サマリ

### パイロット(2026-09-14、500 プロンプトからの縮小版)

本番(5,000 プロンプト、1.5〜3 日)の前に、設計を確かめるため 500 プロンプトでサンプリング → 195 プロンプトでラベル付け → DPO まで一周した。

| 段階 | 実測 |
|---|---|
| サンプリング | 500 プロンプト × 4 応答 = 2,000 件、27 分。ユニーク率 98.4%、応答長の中央値 389 字 |
| ラベル付け | 195 プロンプト × 2 ペア = 390 ペアを 27B で判定(位置スワップ込み、780 回)、約 3 時間 |
| 選好データ | **119 ペア(生存率 30.5%)** |
| DPO | 171 train / 25 val ペア、66 step、2 分。train loss 0.693 → 0.53 |

**(a) 位置依存率の実測:20.8%。ただし勝者の逆転は 4.1% だけ。**

| 内訳 | 割合 |
|---|---|
| 両順序が一致して決着(= 選好データになる) | 30.5% |
| 両順序とも引き分け(Judge が本当に差を認めない) | **48.7%** |
| 位置依存(提示順で判定が変わった) | 20.8% |
| ↳ うち勝者そのものが逆転 | **4.1%** |
| 先頭有利率(不偏なら 50%) | 54.9% |

Phase 7 の「実力差が小さいほど位置依存が上がる」(大差 4〜8%、近い 18〜22%)の延長線上にある。同じモデルの 4 サンプル同士でも 20.8% で、**近いモデル同士の比較(18〜22%)と同程度**だった。「差ゼロならさらに跳ね上がる」という §5.1 の予想は外れた。

重要なのは内訳で、**食い違いの大半(20.8% 中 16.7%)は「片方の順序では引き分け、もう片方では決着」であり、勝者が逆になるのは 4.1% しかない。** スワップを省略した場合に混入する明確に誤ったラベルは 4% 程度で、当初恐れたほどではない(`dpo_label_smoothing` で吸収できる範囲)。

**最大の損失はスワップではなく「両方とも引き分け」の 48.7%。** Judge が「どちらも同じくらい悪い」と判断するペアが半分を占める。ここを減らすのが本番の効率を決める(§1 の (c))。

**(b) DPO は動くが、171 ペアでは汎化を測定できない。**

train loss は 0.693(= ln 2、学習前の値)から 0.53 まで下がり、**損失関数・勾配・参照 log 確率のキャッシュはすべて正しく動いている**。一方 val は 0.689 → 0.693 で動かず、reward accuracy は 0.50 前後。ただし **val が 25 ペアしかないので、これは「汎化しない」証拠ではなく「測れない」**(精度の分解能が 1/25 = 4%)。本番のデータ量で測り直す必要がある。

観察:`logp_chosen` −114 に対し `logp_rejected` −184。chosen の方が短い(平均 318 字 vs 497 字、72% のペアで chosen が短い)ため、log 確率の和が機械的に大きくなる。**DPO は応答を短くする方向に押す。** 繰り返しを消す目的には合っているが、行き過ぎて素っ気なくなる危険があるので、本番では応答長の分布を監視する。

**(c) 繰り返し度という安価な指標が、Judge の判定の 79% を当てる。**

単語 5-gram の重複率(`1 − ユニーク数 / 総数`)を計算すると:

| | chosen | rejected |
|---|---|---|
| 繰り返し度の平均 | 0.037 | **0.124** |

196 ペアのうち、この指標で差がついた 96 ペアでは **79% で Judge と同じ側を選ぶ**。判定理由の 54% に「repetition」が現れることとも整合する。**Judge の判断は繰り返しに強く駆動されている。**

使い道:判定前にこの指標でペアを選別すれば、「両方とも引き分け」の 48.7% を減らせる。ただし繰り返しの差が大きいペアばかり選ぶと、他の原則(正確さ・言語・脱線しない)が選好データに現れなくなるので、**選別したペアと無作為のペアを混ぜる**必要がある。

### 本番(進行中、2026-09-14〜)

5,000 プロンプト、`--no-swap`、ラベル平滑化 ε 0.1。ラベル付けの実測**決着率 58.3%**(パイロットのスワップ付き 30.5%、事前見積もり 42.9%)。判定プロンプトに「先に決めてから一文で理由を書く。理由欄で考え直さない」を足した副次効果で、Judge が引き分けに逃げる回数が減ったと考えられる。最終的に約 5,700 ペアの見込み。

**データ量と DPO の効果(val 141 ペアを全サイズ共通に固定、`scripts/phase09_curve.py`)**

| 学習ペア数 | val loss | reward accuracy | reward margin |
|---|---|---|---|
| 200 | 0.6660 | 60.3% | +0.078 |
| 400 | 0.6317 | 63.2% | +0.209 |
| 600 | 0.6243 | 66.2% | +0.288 |
| 840 | 0.6142 | 67.6% | +0.449 |

3 指標とも単調に改善し、840 ペアでも頭打ちになっていない。**パイロットの 171 ペアでは val が 25 ペアしかなく「効果なし」に見えたが、実際には測定できていなかっただけ。** 学習前の val loss は ln 2 = 0.693。

**繰り返しは 11 分の 1 に減った(840 ペアの DPO、チャット用プロンプト 20 件、T=0.7)**

| 指標 | SFT(v1.0-Chat) | DPO(840 ペア) |
|---|---|---|
| 繰り返し度(単語 5-gram の重複率) | 0.1848 | **0.0167** |
| 繰り返しゼロの応答 | 6 / 20 | **15 / 20** |
| 応答長の平均 | 744 字 | 382 字 |

20 件中 13 件で改善、悪化は 1 件。**Phase 8 §5 で「Phase 9 の最重要指標」とした繰り返しが、840 ペアという少量で解消した。** Constitution の `no_repetition` / `concise` が設計どおりに効いた証拠。

応答長が半減したのは想定どおり(§1 (b) の予測)。SFT の 744 字の大半が反復だったので、反復が消えれば短くなるのは健全な縮み方。ただし**過度に短くなる危険は残る**ので、データが増えた時点で再測定する。

### 最終結果(2026-09-15、`experiments/20260915_dpo_v1_0`)

**v1.0-DPO = v1.0-Chat から DPO。2,450 ペア × 3 エポック(918 step)、19 分。β 0.1、ラベル平滑化 0.1、lr 2e-6。**

| モデル | Judge 勝率 vs v1.0-Chat | 繰り返し度 | 平均応答長 | val reward accuracy |
|---|---|---|---|---|
| v1.0-Chat(参照方策) | — | 0.1442 | 432 字 | — |
| **v1.0-DPO** | **73.0%** | **0.0401** | 293 字 | 77.5% |

内訳は **DPO 23 勝 / SFT 0 勝 / 引き分け 27**。Qwen3.5-0.8B に対しても 17.0% → 20.0% に改善。
plan_09 の期待値(55〜70%)を上回った。

**繰り返しの解消が主因であることの確認。** 27B Judge の理由文 50 件に現れる語:

| 語 | 件数 |
|---|---|
| coherent(一貫性) | 41 |
| repetition / repeat / loop(繰り返し) | 32 |
| short / length(長さ) | 1 / 0 |

理由文の実例:「B は繰り返しの無意味なループで、何の情報も与えていない」「A は最初の一文で正答(Paris)を出しているが、B は支離滅裂で質問に答えていない」。

**長さとの相関は結果であって原因ではない。** バイアス分析では「長い方の勝率 0.0%」(決着 23 ペア全部で短い方が勝ち)、平均文字数は DPO 261 字 / SFT 762 字と大差がついた。しかし Judge が挙げる理由は一貫性と繰り返しで、長さには 1 件しか触れていない。**SFT の応答が長いのはループするからで、負けるのもループするから。** Phase 8 §7 で「長さは『止まれるか』の代理変数」と書いたのと同じ構造(今回は『ループしないか』の代理変数)。

**過度に短くなる副作用は出なかった。** チャット用プロンプト 50 件で、極端に短い応答(40 字未満)は SFT・DPO(step 600)・DPO(最終)とも 12 件で変わらない。応答長の減少(432 → 293 字)は反復が消えた分。§1 (b) で予測した危険は現実化しなかった。

**3 エポックは長すぎなかった。** step 600 と最終を比べると、繰り返し度 0.0564 → 0.0401、反復ゼロの応答 33 → 37 件と最終版の方が良い。ただし val の reward accuracy は step 100 の 80.0% から最終 77.5% へ微減し、reward margin だけが +0.26 → +0.70 と伸び続けた。**精度が横ばい・低下しながらマージンだけ伸びるのは、識別が良くなったのではなく参照方策から離れているだけ**(過剰最適化の兆候)。生成品質では最終版が良かったので採用したが、これ以上エポックを増やすのは危険。

**位置依存率 32%、先頭有利率 +10.0% は過去最高。** Phase 7 §5.1 の「実力差が小さいほど位置依存が上がる」の延長。ただし SFT の勝ちが 0 件なので、勝敗の向きは揺るがない。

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

- Judge(27B、think オフ)は 1 回約 13 秒。位置スワップありは 1 ペア 2 回。パイロットの実測は 780 回で約 3 時間(13.8 秒/回)。
  - **生存率 30.5%(スワップあり)** なので、5,000 プロンプト × 2 ペア = 10,000 ペアを判定して得られるのは約 3,050 ペア、20,000 回 ≈ **3 日**。
  - スワップなしなら 10,000 回 ≈ 1.5 日。**明確に誤るラベルは 4.1%** で、`dpo_label_smoothing`(ε 0.1 程度)で吸収できる範囲。
  - 効率を上げる鍵は「両方とも引き分け」の 48.7% を減らすこと(§1 (c) の繰り返し度による事前選別)。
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
- **判定ログ(sqlite キャッシュ)から位置依存率を後付けで復元しようとして失敗した。** 「行が 2 つで 1 ペア」と仮定したが、同じ応答同士のペアは 2 回目の問い合わせがキャッシュに当たって行が挿入されず、並びがずれる。再構成した決着数 49 件に対し実ファイルは 77 件で、誤差ではなく方法の誤りだった。**測りたいものはスクリプトに記録させる**(`label_to_jsonl` が `*.stats.json` を書くようにした)。一度ユーザーに 33% と報告してから取り消したので、推定値を実測値として出さないこと。
- **学習曲線を測るとき、サイズごとに val を切り直すと比較にならない。** 最初の測定では各点が別々の val を使っており、精度が 75% → 67.6% と下がって見えた。val を全サイズ共通に固定したら単調増加になった。誤った測定値は `experiments/dpo_curve_invalid_varying_val.jsonl` に改名して残してある。
- **Judge の出力が途中で切れてジョブ全体が落ちた。** 27B が理由文の中で考え込み("Wait, let's re-calculate...")、`num_predict` 1024 に達して JSON が閉じないまま返った。1 万回の判定では必ず起きる。対策は 3 つ:(1) 切れた出力から `winner` だけ正規表現で拾う(`salvage_winner`)、(2) それでも読めないペアは飛ばして続行、(3) 判定プロンプトで「理由欄で考え直すな」と明示。(3) は決着率の向上という副産物もあった。
- **`MyLLMRunner.generate`(評価で使う)は top_p を適用しないが、`chat_reply`(対話 CLI)は既定で top_p 0.9 を使う。** 同じモデル・同じ温度でも、評価で見る応答は対話で見るものより冗長になる(SFT の平均 432 字 → 762 字)。両モデルを同じ条件で測っているので比較は公平だが、**評価の絶対値は実際の使用感より悪い**。過去の評価(v1.0、SFT)との比較可能性を保つため今回は変更していない。Phase 10 以降で揃えるか、どちらの設定で測るかを決める。
- **中断・再開で、ペアが 1 つも残らなかったプロンプトが再処理される。** 再開判定は出力 JSONL にある id を見るが、全ペアが引き分けだったプロンプトは 1 行も書かれないため「未処理」に見える。パイロットでは 100 プロンプト処理済みのうち 55 しか記録されず、45 件を二度判定した。**本番は 3 日かかり中断も想定されるので、処理済み id を別ファイルに残すよう直してから回す。**

## 9. 参考文献

- Rafailov et al. 2023, "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" §4(導出)、§5(理論解析)。
- Bai et al. 2022, "Constitutional AI: Harmlessness from AI Feedback" §1〜4。
- Lee et al. 2023, "RLAIF: Scaling Reinforcement Learning from Human Feedback with AI Feedback" §3。
- Mitchell 2023, "A note on DPO with noisy preferences & relationship to IPO"(label smoothing / conservative DPO)。
- Christiano et al. 2017、Ouyang et al. 2022(RLHF)。
