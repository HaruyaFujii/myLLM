# experiments/ — 実験記録の形式

すべての学習実験・評価実験は、以下の形式で `experiments/` ディレクトリに記録されます。この形式を守ることで、再現性を確保し、過去の実験から学びを引き出せるようにします。

## ディレクトリ命名規則

```
experiments/<YYYYMMDD>_<name>/
```

- `<YYYYMMDD>`：実験を実行した日付(例：20260905)
- `<name>`：実験の簡潔な名前(英数とアンダースコア。例：`bench`、`v0_1`、`sft_v1_0`)

**例：**
- `20260905_phase02_char_tokenizer`
- `20260910_phase04_transformer_base_v1`
- `20260915_phase06_pretraining_run1`

**同名が存在する場合は**、末尾に `_2`、`_3` などの連番を付けます：
- `20260910_transformer_base_v1`
- `20260910_transformer_base_v1_2`
- `20260910_transformer_base_v1_3`

## 各実験ディレクトリの中身

| ファイル/ディレクトリ | 形式 | 説明 |
|---|---|---|
| `config.yaml` | YAML | 実行に使った設定の**完全なコピー**。モデル・学習・データパイプラインの設定が含まれる。再現に必要な情報をすべて含む。 |
| `metrics.jsonl` | JSONL | 1 行 1 レコード(JSON)。必須キーは `step` と `time`(ISO 8601 形式)。その他は自由(`loss`, `val_loss`, `lr`, `grad_norm`, `tokens_per_sec` など) |
| `notes.md` | Markdown | **人間が書く**。実験の目的、途中の観察、分析結果、次にやるべきこと。定性的な学びを記録。 |
| `*.png` | PNG | Loss 曲線、精度推移、その他の図表。matplotlib で生成 |
| `checkpoints/` | ディレクトリ | モデルの重み・optimizer 状態・learning rate scheduler など。**git 管理外** |
| `samples/` | ディレクトリ | テキスト生成サンプル(任意)。定期的に生成したテキスト例を記録 |

## metrics.jsonl の例

```jsonl
{"step": 0, "time": "2026-09-05T10:30:00Z", "loss": 4.621, "lr": 0.001, "grad_norm": 2.143}
{"step": 100, "time": "2026-09-05T10:35:00Z", "loss": 3.842, "lr": 0.001, "grad_norm": 1.876}
{"step": 200, "time": "2026-09-05T10:40:00Z", "loss": 3.195, "lr": 0.0009, "grad_norm": 1.634}
```

各行は学習の 1 ステップでの計測値。グラフ化・分析時に JSON パースして利用。

## ルール

1. **すべての実験を記録する**  
   本実験・失敗実験・デバッグ実験を問わず、スクリプトを実行したら必ず `experiments/YYYYMMDD_name/` を作成し、上記形式で記録します。

2. **Checkpoint 以外は git にコミット**  
   `config.yaml`、`metrics.jsonl`、`notes.md`、図は git で管理します。`checkpoints/` 以下は `.gitignore` で除外されます。

3. **同じ設定の再実行は新規ディレクトリを作成**  
   既存の実験ディレクトリを上書き・更新しないでください。同じ設定で再度実行する場合は、`_2`、`_3` などの新しいディレクトリを作ります(ランダム性の違いを追跡するため)。

4. **notes.md には「何を試したか」「何が分かったか」を書く**  
   ```markdown
   ## 目的
   Transformer のヘッド数を 4 → 8 に増やした効果を測定。
   
   ## 実装内容
   - num_heads: 4 → 8
   - d_model: 64 のまま(head_dim は 16 → 8)
   - Phase 04 の実験として学習
   
   ## 観察
   - Loss: 大幅に改善(6.0 → 4.5)
   - 学習は安定
   - 推論速度は 10% 低下
   
   ## 考察
   ヘッド数を増やすと表現力が上がり loss が低下。
   ただし計算コストも増える。次は d_model も増やしてみる。
   
   ## 次のステップ
   d_model = 128, num_heads = 8 で試す
   ```

## ベンチマーク結果

`make bench` で実行したハードウェア性能測定の結果は、`experiments/YYYYMMDD_bench/metrics.jsonl` に自動保存されます。Phase 00 でのセットアップ確認に使用。
