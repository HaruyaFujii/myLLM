# Phase 10 — Reasoning(reasoning SFT + GRPO)

## 1. 目的と結果(結果は末尾 §7 に追記)

「問題 → 思考 → 回答」の形式を小型モデル(v1.0-DPO、100.7M)に教え、検証可能な報酬で
方策を強化学習する。成果物は v1.0-RSFT(reasoning SFT)と v1.0-R(GRPO)。

計画(`plans/plan_10.md`)からの変更 2 点(2026-09-15、HANDOFF §3.1):

| 変更 | 理由 |
|---|---|
| Qwen 27B の思考蒸留をやめ、思考過程もテンプレートで生成 | 自作問題なので解き方も書ける。27B に 8K 問解かせると 200 時間。テンプレートはゼロ秒で常に正しい |
| 生成をバッチ化(`generate_batch`) | GRPO の時間の 9 割は生成。batch 8 で 5 倍、32 で 15 倍 |

## 2. なぜ思考を書かせるか(Chain-of-Thought)

Wei et al. 2022 の観察:「途中の計算を書いてから答える」と、書かずに答えるより算術・論理の
正答率が上がる。理由は Transformer の 1 ステップの計算量が固定なことにある。`23 + 45` の答えを
1 トークン目で出すには繰り上がりまでを 1 回の forward で解く必要があるが、「3 + 5 = 8、20 + 40 = 60、
68」と書けば各ステップは 1 桁の足し算で済む。**思考トークンは計算のための作業領域**。

Phase 7 で v1.0 の算術正答率は 0%(`notes/phase07_evaluation.md`)。原因は桁上がりの規則を
学べていないことだった。Phase 10 の仮説:手順を明示した例を見せれば(SFT)、さらに正解に報酬を
与えれば(GRPO)、1〜2 桁の算術は解けるようになる。

## 3. 思考タグの形式(`myllm/posttrain/format.py`)

```
<|im_start|>user
What is 23 + 45?<|im_end|>
<|im_start|>assistant
<|think|>Ones: 3 + 5 = 8. Rest: 20 + 40 = 60. Total: 60 + 8 = 68.<|/think|>68<|im_end|>
```

- `<|think|>` / `<|/think|>` は Phase 3 で予約した特殊トークン(ID 32772 / 32773)。
  assistant の発話内だけ特殊トークンとして符号化する(`chat_template.ASSISTANT_SPECIAL`)。
  user 側の同じ文字列は普通の文字として扱い、入力で会話構造を壊せないようにする。
- `parse` はタグが壊れていても回答を拾う。**正誤と形式を別々に報酬にする**ため
  (`format_reward`:1.0 / 0.5 / 0.0)。

## 4. reasoning SFT(`configs/train/rsft_v1_0.yaml`)

- 初期値:v1.0-DPO。データ:算術・カウント・並べ替え 11,600 問(思考はテンプレート)+
  Phase 8 の会話 2,899 件(20%、忘却防止)。val は reasoning 400 問と en_smoltalk。
- Trainer は Phase 8 と同じ(`SFTDataset`、assistant 部分だけ loss)。906 step、約 40 分。
- 引き算のテンプレートは当初「Ones: 4 - 2.」で結果を書いていなかったので、繰り下がりを含めて
  「Ones: 3 < 8, so borrow 10: 13 - 8 = 5. Rest: 30 - 20 = 10. Total: 10 + 5 = 15.」に直した
  (`tests/test_reasoning_tasks.py` で全 2 桁の組の途中式を検算)。

## 5. GRPO の理論(Shao et al. 2024「DeepSeekMath」§4)

### 5.1 方策勾配から GRPO まで

方策 π_θ(y|x) の期待報酬 J(θ) = E_{y〜π_θ}[r(x, y)] の勾配は

    ∇J = E[ r(x, y) ∇log π_θ(y|x) ]                       (REINFORCE)

そのままだと分散が大きい。報酬から基準値 b(x) を引いても期待値は変わらないので
A = r − b(x) をアドバンテージと呼び、PPO では b(x) を価値関数(critic)として別のネットワークで学習する。
critic は方策と同じ大きさのモデルになりメモリが 2 倍要る。

GRPO は critic を捨て、**同じ問題から G 本サンプルして、その平均を基準値にする**:

    A_i = (r_i − mean(r_1..r_G)) / std(r_1..r_G)

「この問題にしては良い応答か」を G 本の中の相対順位で測る。全員同じ報酬なら A = 0 で、
その問題からは何も学ばない(易しすぎる・難しすぎる問題は自動的に無視される)。

### 5.2 目的関数(トークン単位、最大化)

    L = (1/Σ|y_i|) Σ_i Σ_t [ min( ρ_{i,t} A_i, clip(ρ_{i,t}, 1−ε, 1+ε) A_i ) − β KL_{i,t} ]

    ρ_{i,t} = π_θ(y_{i,t} | x, y_{i,<t}) / π_old(y_{i,t} | x, y_{i,<t})
    KL_{i,t} = π_ref/π_θ − log(π_ref/π_θ) − 1            (k3 推定量、≥ 0)

- ρ は「生成した時の方策 π_old」との比。同じサンプルで何回も更新すると π_θ が π_old から
  離れていくので、clip で信頼領域に留める(PPO)。**本実装は生成した方策で 1 回だけ更新する
  (μ = 1)ので ρ = 1、clip は効かない。** 式は一般形で書き、テストで clip の挙動を確認している
  (`tests/test_grpo.py`)。
- KL は参照方策 π_ref(= reasoning SFT の重み、凍結)からの逸脱を罰する。DPO の β と同じ役割。
  k3 推定量(Schulman 2020)は 1 サンプルの推定でも非負で分散が小さい。
- 平均はトークン単位(Dr. GRPO / DAPO の流儀)。系列ごとに平均してから足すと、長い応答の
  1 トークンの重みが軽くなり「長く書くと罰が薄まる」抜け道になる。

### 5.3 実装対応(`myllm/posttrain/grpo.py`、`rewards.py`)

| 式 | コード |
|---|---|
| G 本のサンプル | `GRPODataset.rollout` → `generate_batch(model, prompt_ids, G, ...)` |
| r_i | `rewards.combined_reward` = 正誤(`verify_exact`)+ 0.5 × 形式(`format_reward`) |
| A_i | `rewards.group_advantages`(N, G) |
| log π_old、log π_ref | `GRPODataset.sample_batch` で勾配なしに forward(`token_log_probs`) |
| ρ、clip、KL、平均 | `grpo_loss` |
| ∇ | `Trainer` の `nn.value_and_grad(model, loss_fn)`(DPO と同じ入口) |

MLX の作法:生成と π_old / π_ref の forward は `value_and_grad` の**外**で行い、`mx.eval` 済みの
配列を loss に渡す。変換の中で生成すると、ループ全体がトレースされて遅く、勾配も不要な所に流れる。
π_ref は init_from の重みを載せた**別インスタンス**(`ref_model.freeze()`)。DPO では log π_ref を
事前計算してキャッシュできたが、GRPO は系列が毎回新しいので毎回 forward する。

### 5.4 生成側の設計

- temperature 1.0、top-p なし。ρ の分母 π_old は「実際にサンプルした分布」でなければならない。
  top-p で裾を切ると π_old と π_θ の比が合わなくなる(off-policy 補正が要る)。
- G = 8、1 step に 16 問(4 問 × 勾配累積 4)。`generate_batch` は同一プロンプトを G 本まとめて
  進めるので、パディングなしでバッチ化できる。
- 停止トークン(`<|im_end|>`)で止まった応答には学習系列でも `<|im_end|>` を付ける。
  「止まり方」も方策の一部として報酬で強化される(止まらない応答は形式報酬が下がる)。
- 生成例は 20 回に 1 グループ `rollouts.jsonl` に残す(報酬ハッキング・長さ暴走を目で確認する)。

## 6. 小型モデルで起きうる現象(観察項目)

- **形式だけ学ぶ**:形式報酬 0.5 は正誤 1.0 より軽いが、正解が出ないうちは形式だけで A が立つ。
  形式遵守率が 100% に張り付いた後に正答率が伸びるか。
- **応答長の暴走**:KL とトークン単位平均で抑える設計。`response_len` の推移を見る。
- **エントロピー崩壊**:G 本が全部同じ応答になると A = 0 で学習が止まる。`clip_frac` と
  報酬の標準偏差、rollouts の多様性で確認。
- **カテゴリ間の不均衡**:易しいカテゴリ(カウント)に報酬が集中し、算術が置き去りになる可能性。
  カテゴリ別 held-out で見る。
- **logic への汎化**:学習していないカテゴリ。形式は移るはずだが、正答率は上がらないと予想。

## 7. 結果(実測)

### 7.1 reasoning SFT(2026-09-15、906 step、約 40 分、`experiments/20260915_rsft_v1_0`)

val loss:reasoning 0.170 → 0.046、en_smoltalk 1.726 → 1.742(Phase 8 の SFT 直後は 1.680。
DPO を経て少し上がった値からほぼ動かず、20% の replay で忘却は抑えられている)。

held-out(各 400 問、greedy、`scripts/eval.py --reasoning`):

| category | v1.0-DPO 正答率 | v1.0-RSFT 正答率 | 形式遵守 | 平均トークン |
|---|---|---|---|---|
| arithmetic | 0% | **33.8%** | 100% | 42.8 |
| counting | 0% | **96.0%** | 100% | 28.8 |
| sorting | 0% | **72.2%** | 100% | 40.8 |
| logic(未学習) | 0% | 0.0% | **0%** | 23.0 |

読み取り:
- **形式は 3 カテゴリで 100%**。Phase 7 で 0% だった算術が 34% まで来た(1〜2 桁の加減乗)。
  DPO モデルの 0% は「文章で答える」ためで、完全一致の採点では取れない(能力の下限ではない)。
- 算術の誤りは**手順の構造ではなく 1 桁の計算事実**。「4 x 8 = 32. Sum: 120 + 32 = 144」
  「Ones: 5 - 6 = 0」(繰り下がりの分岐に入らない)「8 x 70 = 640」。演算別:加算 43%、
  減算 42%、乗算 19%。乗算は 2 桁 × 1 桁の部分積が 3 桁になる所で崩れる。
- カウントは 96%(文字を 1 つずつ書き出す手順が効く)。並べ替えは 72% で、数字を写し間違える
  (51, 18, 10 → 「51, 11, 10」)か、比較の結論だけ誤る。
- **logic は形式 0%**。学習していないプロンプト形式には思考タグを一切使わず、DPO 時代の文章で
  答える(「No, Ken is not a flower. Ken is not a flower.」)。**形式の汎化は起きなかった**。
  SFT は「見たプロンプト分布 → 形式」を学ぶだけで、「どんな問いにも思考してから答える」という
  方針にはならない。GRPO で変わるかは観察項目(§6)。

### 7.2 GRPO

(学習後に追記)

## 参考文献

- Wei et al. 2022, "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models".
- Shao et al. 2024, "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models" §4.
- DeepSeek-AI 2025, "DeepSeek-R1" §2(RLVR による reasoning の創発)。
- Lambert et al. 2024, "Tülu 3"(RLVR:検証可能報酬)。
- Liu et al. 2025, "Understanding R1-Zero-Like Training"(Dr. GRPO、長さバイアス)。
- Schulman 2020, "Approximating KL Divergence"(k3 推定量)。
