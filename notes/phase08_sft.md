# Phase 08 — Instruction Tuning(SFT で v1.0-Chat)

作成日:2026-09-07/08。コードは `myllm/posttrain/{chat_template,sft_dataset}.py`、`configs/train/sft_v1_0.yaml`、`myllm/inference/chat.py`、`scripts/chat.py`。

## 1. 結果サマリ

**v1.0-Chat = v1.0-base(100.7M)から SFT。3,051 step、100M トークン相当、3 時間 18 分、平均 8,600 tok/s。**
学習データ:既存の人手データ 4 種、99,872 会話(44.6M トークン、うち学習対象 = assistant 発話 30.8M)。除外 933 件(assistant が seq_len で切れたもの)。

| | 開始時 | 最終 |
|---|---|---|
| train loss | 3.15 | 2.12 |
| val 英(SmolTalk) | — | **1.6797** |
| val 日(oasst2-ja) | — | **2.6144** |

**Judge ペア比較(27B、位置スワップ、質問プロンプト 50 件)**

| 比較 | 勝率 | 内訳(Chat / 相手 / 引き分け) |
|---|---|---|
| **v1.0-Chat vs v1.0-base** | **71.0%** | 22 / 1 / 27 |
| ↳ 英語のみ | 64% | 8 / 1 / 16 |
| ↳ 日本語のみ | **78%** | 14 / 0 / 11 |
| v1.0-Chat vs Qwen3.5-0.8B | 17.0% | 8 / 39 / 3 |

**プローブタスク(素の続きの尤度。SFT が base の分布をどう動かしたか)**

| タスク | v1.0-base | v1.0-Chat | 差 |
|---|---|---|---|
| code_completion | 22% | **34%** | +12 |
| ja_grammar | 64% | **69%** | +5 |
| en_facts | 69% | 62% | **−7** |
| arithmetic | 0.5% | 0.0% | −0.5 |

## 2. SFT は何をしたか

**base モデルは質問を「続けるべき文」として扱う。** 同じ質問への応答を並べると差が分かる。

> Q: What is the capital of France?
> **base(742 字)**: ` (I want to know what you are looking for!)\nSimon & Schuster:\nThe capital of the United Kingdom is Paris, and is located in the heart of France. …`
> **Chat(184 字)**: `The capital of France is Paris. The capital of the French colonies, Paris, France. …`

base は「質問文が載っている Web ページの続き」を書こうとして、メタな独り言・出版社名・別の見出しを生成する。Chat は**まず質問に答える**。27B Judge の理由文も「A は Paris を正しく答えているが、B は事実誤認を並べている」と、この差を指摘している。

**SFT で獲得したもの:**
1. **応答の開始位置**。質問の直後から答えを書く。
2. **停止**。`<|im_end|>` を出して自分で終わる(§4)。
3. **日本語での改善が大きい**(78% vs 英語 64%)。base の日本語は Wikipedia 風の羅列に流れやすく、質問応答の形から最も遠かった。

**SFT で獲得しなかったもの:** 知識、正確さ、推論。事実は相変わらず間違える(「パリはフランス植民地の首都」)。**SFT は形式を教えるのであって、中身を増やさない。** これは Ouyang et al. 2022 の InstructGPT でも同じで、知識は事前学習で決まる。

## 3. loss マスク:なぜ assistant だけを学習するか

`tokenize_with_mask` は assistant の content と直後の `<|im_end|>` だけ mask = 1 にする。user 発話まで学習させると:
- モデルの容量が「もっともらしい質問を作る」ことに使われる。評価では一度も使わない能力。
- 会話データの user 発話は人が書いたもので、モデルが生成する必要がない。

`<|im_end|>` を含めるのは**「ここで喋り終える」を学ばせるため**。これを外すと停止トークンを出さず、max_tokens まで書き続ける。実装は `y` の該当位置を `IGNORE_INDEX`(−1)にするだけで、`Trainer` は事前学習と同じものを使う(`losses_mlx.cross_entropy` が −1 を除く)。**SFT 専用の学習ループは書いていない。**

## 4. 停止トークンは学習できた

温度を変えて `<|im_end|>` が出るかを確認した(プロンプト「What is the capital of France?」、最大 150 トークン)。

| 設定 | 生成長 | 停止トークンで終了 |
|---|---|---|
| T=0.0(greedy) | 34 | はい |
| T=0.3, top_p 0.9 | 60 | はい |
| T=0.7, top_p 0.9 | 150 | いいえ(打ち切り) |
| T=0.7, top_p 0.95 | 34 | はい |

4 回中 3 回は自分で止まる。base モデルにはこの能力が無い(常に max_tokens まで書く)。

## 5. 最大の弱点:繰り返し

**すべての温度で、greedy(T=0.0)でも同じ文を繰り返す。**

> T=0.0: `The capital of France is Paris, and it is located in the heart of France. The capital of France is Paris, and it is located in the heart of France.`

サンプリングの問題ではない(greedy でも起きる)。**モデルが「もう言った」ことを追跡できていない。** 100M パラメータでは、注意機構が数百トークン前の自分の出力を「既出」として扱う余裕がない。典型的な小規模モデルの退化(degeneration)。

対処の候補と、この Phase で採らなかった理由:
- **repetition penalty**(生成時にペナルティ):症状を隠すだけで、モデルは変わらない。評価が甘くなる。
- **epoch を増やす**:過学習に向かうだけで、繰り返しは減らない(容量の問題)。
- **DPO**(Phase 9):**これを採る。** `configs/constitution.yaml` の `no_repetition`(「同じことを繰り返さない。文や句の反復は失敗のしるし」)と `concise` が、まさにこの症状を狙った原則。同じプロンプトへの 4 サンプルのうち繰り返しの少ないものを chosen にすれば、モデル自身の分布の中から改善できる。**Phase 9 で効果を測る最重要の指標。**

## 6. プローブの入れ替わり(SFT の副作用)

コード +12、日本語文法 +5 に対し、**英語の事実は −7**。プローブは素の続きの尤度で測る(チャットテンプレートを使わない)ので、**SFT が base の分布をどう動かしたか**が見える。

- **コードが初めて chance(25%)を超えた**(22 → 34%)。SmolTalk にコード片が含まれるため。事前学習データ(FineWeb-Edu + Wikipedia)に無かったものが、10 万会話の SFT で少し入った。
- **英語の事実が下がった**のは、分布が「会話の応答」寄りに動いた分、Wikipedia 風の事実文の尤度が相対的に下がったため。**能力を失ったのではなく、確率質量を別の文体に移した。** チャット形式で聞けば「Paris」と正しく答える(§2)ので、この −7 は測り方の副作用。
- 教訓:**base 用の指標を Chat モデルにそのまま当てると誤読する。** Phase 9 以降は Judge と、チャット形式のプローブを主に見る。

## 7. Judge のバイアス:長さの符号が反転した

| ペア | Spearman(長さの差, 結果) | 長い方の勝率 | Chat が長い時 / 短い時の勝率 |
|---|---|---|---|
| vs v1.0-base | **−0.415** | 8.7% | 53.6% / 77.8% |
| vs Qwen 0.8B | −0.228 | 56.4% | 8.8% / 21.2% |

Phase 7 の base 同士では Spearman ±0.01(無相関)だったのに、**Chat では強い負の相関**が出た。「Judge が簡潔さを好むようになった」のではなく**交絡**である:base は質問に答えず 593 字だらだら続け、Chat は 370 字で答えて止まる。**長さは「止まれるか」の代理変数になっていて、止まれる方が良い**という関係が Spearman に出ている。

**教訓:長さと勝率の相関は、長さを作っている原因を見ないと解釈できない。** Phase 9 で DPO をかけた後は「同じく止まれるモデル同士」の比較になるので、そこで初めて純粋な冗長性バイアスが測れる。

位置依存率は 18〜22% で、Phase 7 §5.1 の「実力が近いほど位置依存が上がる」と整合する(base 同士 20%)。Qwen 0.8B 相手でも 22% と高いのは、Chat が 17% 勝つところまで来て「比較可能な範囲」に入ったため。base の 4〜8% とは別の状況。

## 8. ハマった点

- `scripts/generate.py` の引数は `--max-tokens` で、`--max-new-tokens` ではない(`chat_reply` の引数名と違う)。
- Chat モデルの Judge 評価には**質問プロンプトが要る**。base 用の続きプロンプト(`configs/eval/judge_prompts.jsonl`)をそのまま使うと「Once upon a time…」に対して Chat モデルが挨拶を返し、何を測っているか分からなくなる。`configs/eval/chat_prompts.jsonl`(日英 25 件ずつ、事実 / 説明 / 手順 / 作文 / 推論の 5 種)と `configs/eval/chat.yaml` を新設。
- `eval.py --chat` を足し、`MyLLMRunner` と `OllamaRunner` にチャットテンプレートの適用を切り替える `chat` フラグを付けた。**プローブタスクの尤度計算は chat にしない**(base と同じ土俵で分布の変化を見るため)。
- Ollama の比較対象も `--chat` では `/api/chat` を使う。`raw: True` のままだと instruct モデルに素の続きを書かせることになり、Chat 同士の比較にならない。

## 9. 次の Phase へ

- v1.0-Chat が Phase 9 の**初期方策かつ参照方策**(`configs/train/dpo_v1_0.yaml` の `init_from`)。
- Phase 9 の最重要指標は**繰り返しの減少**(§5)。Constitution の `no_repetition` / `concise` が効くかを、応答長の分布と Judge 勝率の両方で見る。
- 合成データ(`scripts/phase08_synth.py`、Qwen 27B で Self-Instruct)は未実装。既存データ 10 万会話で SFT が成立したので、必要になってから作る。
