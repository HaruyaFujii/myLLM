# Phase 11 — 自分だけのレシピ

## 目的

MyTokenizer / MyDataset / MyArchitecture / MyTrainingRecipe / MyPostTraining / MyEvaluation を、根拠のある実験で決める。アブレーションと簡易スケーリング則で「なぜこの設計なのか」を数字で説明できるようにし、v1.0 のレシピを確定する。

## なぜ今これをやるか

ここまでで全工程が一巡している。各 Phase で立てた仮説(RoPE、RMSNorm、SwiGLU、語彙サイズ、日英比率、数字分割)を統一条件で検証し、「Qwen を改造しただけではない」と言える独自のレシピにする。

## 理論キーワードと読むもの

- スケーリング則(Kaplan et al. 2020、Hoffmann et al. 2022)、compute-optimal、損失曲線のフィッティング。
- アブレーションの方法論:1 要因ずつ変える、seed を複数、統計的な差の判断。
- MoE(Switch Transformer、Fedus et al. 2021;Mixtral;DeepSeekMoE)、ルーティングと負荷分散損失。
- Sliding window attention(Longformer、Mistral)、Multi-head Latent Attention(DeepSeek-V2)。
- 読むもの:Hoffmann et al. 2022 §3、Kaplan et al. 2020 §3、DeepSeekMoE 論文 §2、DeepSeek-V2 論文 §2.1。

## 実装タスク

- [x] `scripts/phase11_ablation.py`(規模は abl 22M・100M トークン、基準 seed 2 本に縮小。理由は notes §1.1):`configs/ablation/*.yaml` を順に v0.2 規模(約 30M、300M トークン)で学習し、val loss と Phase 7 の評価を並べる。seed 2 本ずつ。
  - アーキテクチャ:RoPE vs 学習位置埋め込み、RMSNorm vs LayerNorm、SwiGLU vs GELU、GQA(kv 4)vs MHA、tie_embeddings あり / なし。
  - Tokenizer:語彙 16K / 32K / 64K、数字 1 桁分割あり / なし(Phase 10 の算術で評価)、CJK 1 文字分割あり / なし(Phase 3 §5 で held-out にわずかに有利だった)。
  - データ:日英比率 0.9/0.1、0.8/0.2、0.7/0.3。重複除去あり / なし。
  - 学習:lr、warmup、batch、weight decay。
- [x] `scripts/phase11_scaling.py`(4 サイズ、D = 100M 固定。等 compute 曲線は v0.2 / v1.0 の参考点で代用):10M / 30M / 60M / 125M を同じデータで学習し、パラメータ数 vs 最終 loss を対数プロット、べき乗則をフィット。トークン数を変えた等 compute 曲線も 1 本。
- [x] `myllm/model/mlx_impl/moe.py`(任意、1 つ選ぶ):小規模 MoE(8 experts、top-2)。負荷分散損失。パラメータ数と活性パラメータ数を分けて記録。
- [~] ~~`sliding_attention.py` / `mla.py`~~(MoE を選んだので未実装)(任意、1 つ選ぶ):`ModelConfig` のフラグで切替。
- [x] `myllm/evaluation/ablation_report.py`:全アブレーションを 1 表に。差が seed 間のばらつきを超えているかを表示。
- [x] `configs/model/base.yaml` と `configs/train/v1_0.yaml` を確定レシピに更新(lr のみ変更)。変更理由を `plan_06.md` の変更履歴に書く。
- [x] `notes/phase11_recipe.md`:各アブレーションの結果と採用判断、スケーリング則のフィット、MyArchitecture の実験結果、「MyLLM の設計上の特徴」を 1 ページで。

## 実行と確認

```
uv run python scripts/phase11_ablation.py --group architecture
uv run python scripts/phase11_ablation.py --group tokenizer
uv run python scripts/phase11_ablation.py --group data
uv run python scripts/phase11_scaling.py
uv run python -m myllm.evaluation.ablation_report experiments/ablation_*
```

期待:RoPE・RMSNorm・SwiGLU は既知の通り小差で有利。語彙サイズと日英比率は日本語評価で明確な差。スケーリングのべき指数は −0.05〜−0.1 程度(Kaplan の相場)。

## 実験

- アブレーションの各項目がそのまま実験。追加で:
- v0.2 規模で得た結論が v1.0 規模でも成り立つかを 1〜2 項目で確認する。
- MoE 版と dense 版を「活性パラメータ数一致」と「総パラメータ数一致」の両方で比べる。

## 完了条件

- [x] アブレーション表とスケーリング則のプロットが notes にある(`notes/figs/ablation_*.md`、`notes/figs/scaling.png`)。
- [x] `configs/model/base.yaml` が確定レシピに更新され、理由が記録されている(モデルは据え置き、lr を更新。notes §7.2、plan_06 変更履歴)。
- [x] MyArchitecture の実験を 1 つ以上完了し、採否を判断している(MoE、不採用。notes §5)。
- [x] 確定レシピで v1.0 を再学習するか否かを決め、`plans/README.md` に記載している(今は再学習しない。notes §7.3)。

## 次の Phase への引き継ぎ

- 再学習する場合は Phase 6 → 8 → 9 → 10 を確定レシピで再実行する。
- 確定した `ModelConfig` を Phase 12 のサーバ・量子化で使う。

## 変更履歴

- 2026-09-04:初版。
- 2026-09-04:Tokenizer のアブレーションに CJK 分割規則を追加(Phase 3 の結果より)。
- 2026-09-16〜17:規模を abl 22M・100M トークン・基準 seed 2 本に縮小して実施(1 run 55 分、計 28 run + 確認 2 run)。重複除去の有無は省略(dedup で消えた文書が 0.5% のため)。MoE を MyArchitecture に選択。**Phase 11 完了**:lr 6e-4 → 1.2e-3 のみ変更、再学習は保留。
