# Phase 11 アブレーション(自動生成: myllm/evaluation/ablation_report.py)

## confirm

基準 = `base`(seed 1 本、val 平均 3.8727、seed 間のばらつき ±nan)。★ = 差がばらつきの 2 倍を超える。

| variant | seed | params | val en | val ja | val mean | Δ mean | tok/s | done |
|---|---|---|---|---|---|---|---|---|
| base | 0 | 100.7M | 3.9293 | 3.8162 | 3.8727 | +0.0000  | 8,762 | ✓ |
| base_lr2x | 0 | 100.7M | 3.8772 | 3.7668 | 3.8220 | -0.0507  | 8,783 | ✓ |
| base_recipe | 0 | 110.2M | 3.8799 | 3.7751 | 3.8275 | -0.0452  | 8,243 | ✓ |

(基準の val en 3.9293 / ja 3.8162)

