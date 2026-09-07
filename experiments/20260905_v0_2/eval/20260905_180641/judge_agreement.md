# Judge の一致率

入力: `/Users/fh/dev/llm/experiments/20260905_v0_2/eval/20260905_180641/eval.json`

## 全ペア

| Judge | ペア数 | a の勝率 | a / b / tie |
|---|---|---|---|
| llm-judge/claude-code/claude-opus-5 | 150 | 17.3% | 8 / 106 / 36 |
| llm-judge/ollama/qwen3.8:27b | 150 | 15.3% | 3 / 107 / 40 |

| Judge X | Judge Y | 一致率 | Cohen κ | 決着ペアの一致率(n) |
|---|---|---|---|---|
| llm-judge/claude-code/claude-opus-5 | llm-judge/ollama/qwen3.8:27b | 89.3% | 0.752 | 100.0% (104) |

## a = myllm/20260905_v0_2, b = ollama/qwen3.5:0.8b

| Judge | ペア数 | a の勝率 | a / b / tie |
|---|---|---|---|
| llm-judge/claude-code/claude-opus-5 | 50 | 5.0% | 1 / 46 / 3 |
| llm-judge/ollama/qwen3.8:27b | 50 | 6.0% | 0 / 44 / 6 |

| Judge X | Judge Y | 一致率 | Cohen κ | 決着ペアの一致率(n) |
|---|---|---|---|---|
| llm-judge/claude-code/claude-opus-5 | llm-judge/ollama/qwen3.8:27b | 94.0% | 0.672 | 100.0% (44) |

## a = myllm/20260905_v0_2, b = ollama/qwen3.5:2b

| Judge | ペア数 | a の勝率 | a / b / tie |
|---|---|---|---|
| llm-judge/claude-code/claude-opus-5 | 50 | 3.0% | 0 / 47 / 3 |
| llm-judge/ollama/qwen3.8:27b | 50 | 1.0% | 0 / 49 / 1 |

| Judge X | Judge Y | 一致率 | Cohen κ | 決着ペアの一致率(n) |
|---|---|---|---|---|
| llm-judge/claude-code/claude-opus-5 | llm-judge/ollama/qwen3.8:27b | 92.0% | -0.031 | 100.0% (46) |

## a = myllm/20260905_v0_2, b = myllm/20260904_v0_1

| Judge | ペア数 | a の勝率 | a / b / tie |
|---|---|---|---|
| llm-judge/claude-code/claude-opus-5 | 50 | 44.0% | 7 / 13 / 30 |
| llm-judge/ollama/qwen3.8:27b | 50 | 39.0% | 3 / 14 / 33 |

| Judge X | Judge Y | 一致率 | Cohen κ | 決着ペアの一致率(n) |
|---|---|---|---|---|
| llm-judge/claude-code/claude-opus-5 | llm-judge/ollama/qwen3.8:27b | 82.0% | 0.656 | 100.0% (14) |
