# Phase 12 — 拡張性

## 目的

MyLLM を「使えるシステム」に広げる。OpenAI 互換 API サーバ、tool calling、簡易 RAG、エージェントループ、量子化を実装し、Vision / Audio アダプタは Interface だけ定義する。

## なぜ今これをやるか

ユーザーが当初から掲げていた「拡張性をしっかり持った LLM」。Core Model が固まった今、周辺を足しても土台が揺れない。全部を作るのではなく、Interface を意識して 1 つずつ動くものを増やす。Phase 8 以降であれば他 Phase と並行して進めてよい。

## 理論キーワードと読むもの

- OpenAI Chat Completions API の仕様(messages、tools、streaming)。
- Function calling / tool use の学習形式(Toolformer、Schick et al. 2023;Berkeley Function Calling Leaderboard の形式)。
- RAG(Lewis et al. 2020)、埋め込みの作り方(平均プーリング、対照学習)、ベクトル検索。
- ReAct(Yao et al. 2022)、エージェントループの停止条件。
- 量子化:absmax / zero-point、per-channel、group-wise、int8 / int4、LLM.int8(Dettmers 2022)、GPTQ、AWQ。
- マルチモーダルの接続方式:LLaVA(Liu et al. 2023)の projector、`inputs_embeds` による注入。
- 読むもの:OpenAI API リファレンス、ReAct 論文 §3、LLaVA 論文 §3、LLM.int8 論文 §2。

## 実装タスク

- [ ] `myllm/inference/server.py`:FastAPI で `/v1/chat/completions`(streaming 対応)、`/v1/models`。Phase 8 のチャットテンプレートと Phase 5 の KV Cache 生成を使う。`scripts/serve.py`(`make serve RUN=...`)。
- [ ] tool calling:`myllm/posttrain/tools.py` で `<|tool_call|>{json}<|/tool_call|>` 形式を定義。Qwen で合成した tool 呼び出しデータ(電卓、日時、検索のダミー、各 2K)で SFT を追加。サーバで `tools` パラメータを受け、応答から tool_calls を抽出して返す。
- [ ] `myllm/extensions/rag.py`:MyLLM の隠れ状態を平均プーリングした埋め込み(まず学習なし)、numpy による類似検索、検索結果をプロンプトに注入。任意で対照学習による埋め込み改善。
- [ ] `myllm/extensions/agent.py`:ReAct 風ループ(思考 → tool 呼び出し → 観察 → 回答)。最大ステップ数、失敗時の再試行。
- [ ] `myllm/inference/quantize.py`:int8(per-channel absmax)と int4(group-wise)を自作。perplexity と速度の変化を計測し、`mx.quantize` と比較。
- [ ] `myllm/model/mlx_impl/adapters.py`:`ModalityAdapter` Protocol(`encode(raw) -> embeddings`)と `inputs_embeds` への注入点の定義のみ。Vision / Audio の実装はしない。ダミーアダプタでテスト。
- [ ] `myllm/evaluation/tasks/tool_calling.jsonl`:tool 呼び出しの成功率(正しい関数名・引数)を測るタスク 100 問。
- [ ] `tests/test_server.py`(TestClient で API 形式)、`tests/test_quantize.py`(量子化 → 逆量子化の誤差)、`tests/test_adapters.py`。
- [ ] `notes/phase12_extensions.md`:各拡張の設計、tool 成功率、量子化の perplexity / 速度表、アダプタ Interface の設計意図と将来の Vision 接続手順。

## 実行と確認

```
make serve RUN=experiments/<日付>_grpo_v1_0
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"myllm","messages":[{"role":"user","content":"1+1は?"}]}'
uv run python -m myllm.inference.quantize --run experiments/<日付>_grpo_v1_0 --bits 4
uv run python scripts/eval.py --run experiments/<日付>_tools_v1_0 --tasks tool_calling
uv run pytest tests/test_server.py tests/test_quantize.py tests/test_adapters.py -v
```

期待:LM Studio や Open WebUI などの OpenAI 互換クライアントから MyLLM に接続できる。int8 で perplexity 劣化 1% 以内、int4 で数 %。tool 呼び出し成功率は 125M 規模では限定的(50% 前後でも学習の成立とみなす)。

## 実験

- 量子化のグループサイズ 32 / 64 / 128 と perplexity の関係。
- RAG あり・なしで `en_facts` / `ja_grammar` 以外の「文書依存の質問」への正答率を比較する。
- エージェントループの最大ステップを 3 / 5 / 10 にして成功率とコストを見る。

## 完了条件

- [ ] OpenAI 互換クライアントから MyLLM に接続して会話できる。
- [ ] tool 呼び出しの成功率が `report.py` に記録されている。
- [ ] int8 / int4 量子化の perplexity と速度が notes にある。
- [ ] `ModalityAdapter` Interface がテスト付きで定義されている。

## 次の Phase への引き継ぎ

- 本計画の最終 Phase。以降は `plans/README.md` に「v2 計画」を追加する形で拡張する(候補:v1.5 300M、Vision アダプタ実装、より長い文脈)。

## 変更履歴

- 2026-09-04:初版。
