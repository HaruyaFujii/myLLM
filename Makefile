# MyLLM のコマンド早見表。詳細は CLAUDE.md §11。
.PHONY: setup test lint format bench train eval serve clean

UV ?= uv
CONFIG ?=
RUN ?=

setup:            ## 依存をインストール(uv sync)
	$(UV) sync

test:             ## pytest(パリティテスト含む)
	$(UV) run pytest

lint:             ## ruff check + format --check
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:           ## ruff で自動修正と整形
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

bench:            ## ハードウェア実測(MPS / MLX)
	$(UV) run python scripts/bench_hardware.py

train:            ## 学習。例: make train CONFIG=configs/train/v0_1.yaml
	@test -n "$(CONFIG)" || (echo "CONFIG を指定してください: make train CONFIG=configs/train/xxx.yaml"; exit 1)
	@test -f scripts/train.py || (echo "scripts/train.py は Phase 5 で作成します"; exit 1)
	$(UV) run python scripts/train.py --config $(CONFIG)

eval:             ## 評価。例: make eval RUN=experiments/20260904_v0_1
	@test -n "$(RUN)" || (echo "RUN を指定してください: make eval RUN=experiments/xxx"; exit 1)
	@test -f scripts/eval.py || (echo "scripts/eval.py は Phase 7 で作成します"; exit 1)
	$(UV) run python scripts/eval.py --run $(RUN)

serve:            ## OpenAI 互換サーバ。例: make serve RUN=experiments/xxx
	@test -n "$(RUN)" || (echo "RUN を指定してください: make serve RUN=experiments/xxx"; exit 1)
	@test -f scripts/serve.py || (echo "scripts/serve.py は Phase 12 で作成します"; exit 1)
	$(UV) run python scripts/serve.py --run $(RUN)

clean:            ## キャッシュ削除(データ・実験は消さない)
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache
