# 評価レポート — 20260905_v0_2
作成: 2026-09-05T08:18

## Perplexity(val、重複なし窓)

| source | tokens | loss | ppl | bits/token | bits/byte |
|---|---|---|---|---|---|
| en_tinystories | 999,936 | 3.4601 | 31.8205 | 4.9919 | 1.2736 |
| ja_wikipedia | 42,496 | 4.3869 | 80.3891 | 6.3289 | 1.4147 |

(16s)

## プローブタスク(正答率)

| category | n | chance | myllm/20260905_v0_2 | ollama/qwen3.5:0.8b | ollama/qwen3.5:2b |
|---|---|---|---|---|---|
| arithmetic | 200 | 0% | 0.0% | 98.5% | 100.0% |
| code_completion | 50 | 25% | 22.0% | 90.0% | 86.0% |
| en_facts | 100 | 25% | 59.0% | 95.0% | 98.0% |
| ja_grammar | 100 | 25% | 62.0% | 81.0% | 54.0% |

## Judge ペア比較(llm-judge/ollama/qwen3.8:27b、位置スワップ、50 prompts)

| model | BT score | vs myllm 勝率 |
|---|---|---|
| ollama/qwen3.5:2b | 1.7419 | 0.9900 |
| ollama/qwen3.5:0.8b | 1.0824 | 0.9800 |
| myllm/20260905_v0_2 | -2.8243 | nan |
