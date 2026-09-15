"""学習済みモデルの評価(Phase 7)。perplexity → プローブタスク → (任意)Judge によるペア比較。

uv run python scripts/eval.py --run experiments/20260904_v0_1
uv run python scripts/eval.py --run experiments/20260904_v0_1 --config configs/eval/default.yaml --compare qwen3.5:0.8b --judge ollama
uv run python scripts/eval.py --run experiments/20260905_v1_0 --compare-run experiments/20260905_v0_2 --judge ollama   # MyLLM 同士
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.paths import DATA_DIR, PROJECT_ROOT, configure_caches  # noqa: E402

configure_caches()

import mlx.core as mx  # noqa: E402

from myllm.evaluation.bias import PairRecord, bias_report_markdown  # noqa: E402
from myllm.evaluation.judge.debias import compare_both_orders  # noqa: E402
from myllm.evaluation.judge.factory import build_judge  # noqa: E402
from myllm.evaluation.perplexity import HEADER, evaluate_bin  # noqa: E402
from myllm.evaluation.rating import Match, bradley_terry, win_rate  # noqa: E402
from myllm.evaluation.report import build_report, md_table, save_report  # noqa: E402
from myllm.evaluation.runner import MyLLMRunner, run_tasks  # noqa: E402
from myllm.evaluation.tasks.base import load_tasks  # noqa: E402
from myllm.tokenizer.bpe import BPETokenizer  # noqa: E402
from myllm.utils.experiment import ExperimentDir  # noqa: E402


def load_model(run: Path, checkpoint: str | None):
    from myllm.model.config import ModelConfig
    from myllm.model.mlx_impl.model import MyLLM
    from myllm.training.loop import Trainer

    exp = ExperimentDir.open(run)
    cfg = ModelConfig(**exp.load_config()["model"])
    cfg.fast_attention = True
    model = MyLLM(cfg)
    ckpt = exp.checkpoints_dir / checkpoint if checkpoint else Trainer.latest_checkpoint(exp)
    if ckpt is None or not ckpt.exists():
        raise FileNotFoundError(f"checkpoint がない: {ckpt}")
    weights = mx.load(str(ckpt / "model.safetensors"))
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    return exp, model, cfg, ckpt


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "eval" / "default.yaml"
    )
    parser.add_argument("--tokenizer", type=Path, default=DATA_DIR / "tokenizer" / "myllm-32k.json")
    parser.add_argument(
        "--compare", action="append", default=None, help="Ollama のモデル名(複数可)"
    )
    parser.add_argument(
        "--compare-run",
        action="append",
        default=None,
        type=Path,
        help="比較対象にする別の MyLLM の run(複数可)。実力の近いペアで位置バイアスを測るときや、版ごとの成長を追うときに使う",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="評価対象と Ollama の比較対象にチャットテンプレートを適用する(Phase 8 以降の Chat モデル)。--compare-run は base のままなので Chat vs base の比較になる",
    )
    parser.add_argument(
        "--judge",
        choices=["none", "ollama", "claude", "claude-code"],
        default=None,
        help="ollama = Qwen 27B(無料)、claude = Anthropic API(従量課金)、claude-code = claude -p(サブスクリプション)",
    )
    parser.add_argument(
        "--mc-scoring",
        choices=["sum", "mean"],
        default=None,
        help="多肢選択の尤度採点。sum = log 確率の和(既定)、mean = トークン数で割る(長さ正規化)",
    )
    parser.add_argument(
        "--reasoning",
        type=Path,
        default=None,
        help="検証可能タスク(Phase 10)の JSONL。--chat と併用。held-out の正答率・形式遵守率・応答長を出す",
    )
    parser.add_argument(
        "--reasoning-limit", type=int, default=None, help="reasoning の問題数の上限"
    )
    parser.add_argument("--skip-tasks", action="store_true")
    parser.add_argument("--skip-perplexity", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    exp, model, model_cfg, ckpt = load_model(PROJECT_ROOT / args.run, args.checkpoint)
    tok = BPETokenizer.load(args.tokenizer)
    runner = MyLLMRunner(model, tok, name=f"myllm/{exp.path.name}", chat=args.chat)
    print(f"model: {exp.path.name} {model_cfg.n_params_str()}  checkpoint: {ckpt.name}")
    rival_runners: list[MyLLMRunner] = []
    for other_run in args.compare_run or []:
        other_exp, other_model, other_cfg, other_ckpt = load_model(PROJECT_ROOT / other_run, None)
        rival_runners.append(MyLLMRunner(other_model, tok, name=f"myllm/{other_exp.path.name}"))
        print(
            f"rival: {other_exp.path.name} {other_cfg.n_params_str()}  checkpoint: {other_ckpt.name}"
        )
    sections: list[tuple[str, str]] = []
    data: dict = {"run": str(exp.path), "checkpoint": ckpt.name, "n_params": model_cfg.n_params()}

    # ---- 1. perplexity ----
    if not args.skip_perplexity:
        t0 = time.perf_counter()
        results = []
        print("\n[perplexity]\n" + HEADER)
        for src in cfg["val_sources"]:
            r = evaluate_bin(
                model,
                PROJECT_ROOT / src["path"],
                seq_len=int(cfg["seq_len"]),
                name=src["name"],
                max_tokens=int(cfg.get("max_tokens_per_source", 1_000_000)),
                tokenizer=tok,
            )
            print(r.row())
            results.append(r)
        data["perplexity"] = results
        sections.append(
            (
                "Perplexity(val、重複なし窓)",
                md_table(
                    ["source", "tokens", "loss", "ppl", "bits/token", "bits/byte"],
                    [
                        [
                            r.name,
                            r.n_tokens,
                            r.loss,
                            r.perplexity,
                            r.bits_per_token,
                            r.bits_per_byte,
                        ]
                        for r in results
                    ],
                )
                + f"\n\n({time.perf_counter() - t0:.0f}s)",
            )
        )

    # ---- 2. プローブタスク ----
    compare_models = args.compare or cfg.get("compare_models") or []
    if not args.skip_tasks:
        tasks_dir = PROJECT_ROOT / cfg["tasks_dir"]
        task_files = sorted(tasks_dir.glob("*.jsonl")) if tasks_dir.exists() else []
        if not task_files:
            print(f"\n[tasks] {tasks_dir} にタスクがない(scripts/phase07_make_tasks.py で作成)")
        else:
            tasks = [t for f in task_files for t in load_tasks(f)]
            lms: list = [runner, *rival_runners]
            if compare_models:
                from myllm.evaluation.judge.ollama import OllamaRunner, is_available

                if is_available():
                    lms += [
                        OllamaRunner(m) for m in compare_models
                    ]  # タスクは尤度/記号選択なので chat 不要
                else:
                    print("[tasks] Ollama に接続できないため比較対象を省く")
            mc_scoring = args.mc_scoring or cfg.get("mc_scoring", "sum")
            reports = []
            for lm in lms:
                t0 = time.perf_counter()
                rep = run_tasks(lm, tasks, mc_scoring)
                rep["seconds"] = time.perf_counter() - t0
                reports.append(rep)
                print(f"\n[tasks] {lm.name} ({rep['seconds']:.0f}s)")
                for c, a in sorted(rep["accuracy"].items()):
                    print(
                        f"  {c:<18} {a:6.1%}  (n={rep['n'][c]}, chance {rep['chance'].get(c, 0):.0%})"
                    )
            cats = sorted({c for r in reports for c in r["accuracy"]})
            rows = [
                [
                    c,
                    reports[0]["n"][c],
                    f"{reports[0]['chance'].get(c, 0):.0%}",
                    *[f"{r['accuracy'].get(c, float('nan')):.1%}" for r in reports],
                ]
                for c in cats
            ]
            sections.append(
                (
                    f"プローブタスク(正答率、多肢選択の採点 = {mc_scoring})",
                    md_table(["category", "n", "chance", *[r["model"] for r in reports]], rows),
                )
            )
            data["tasks"] = [{k: v for k, v in r.items() if k != "results"} for r in reports]
            data["task_results"] = {r["model"]: [vars(x) for x in r["results"]] for r in reports}

    # ---- 3. Judge によるペア比較(任意) ----
    judge_kind = args.judge or cfg["judge"].get("backend", "none")
    if judge_kind != "none" and (compare_models or rival_runners):
        jcfg = cfg["judge"]
        prompts_path = PROJECT_ROOT / jcfg["prompts"]
        if not prompts_path.exists():
            print(f"\n[judge] {prompts_path} がない")
        else:
            judge, backend = build_judge(judge_kind, jcfg, PROJECT_ROOT)
            prompt_records = [
                json.loads(line)
                for line in prompts_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            prompt_records = prompt_records[: int(jcfg.get("n_prompts", 50))]
            gen_cfg = {
                "max_tokens": int(jcfg.get("max_new_tokens", 128)),
                "temperature": float(jcfg.get("temperature", 0.7)),
            }
            base_seed = int(jcfg.get("seed", 0))
            from myllm.evaluation.judge.ollama import OllamaRunner

            rivals: list = [
                OllamaRunner(other, chat=args.chat) for other in compare_models
            ] + rival_runners
            matches: list[Match] = []
            pairs: list[PairRecord] = []
            for rival in rivals:
                for i, rec in enumerate(prompt_records):
                    p = rec["prompt"]
                    # プロンプトごとに seed を変え、同じ設定なら同じ応答(= Judge キャッシュが効く)
                    a = runner.generate(p, seed=base_seed + i, **gen_cfg)
                    b = rival.generate(p, seed=base_seed + i, **gen_cfg)
                    verdict = compare_both_orders(judge, p, a, b)
                    matches.append(Match(runner.name, rival.name, verdict.final.winner))
                    pairs.append(
                        PairRecord.from_verdict(
                            str(rec.get("id", f"p{i:02d}")),
                            p,
                            runner.name,
                            rival.name,
                            a,
                            b,
                            verdict,
                        )
                    )
                wr = win_rate(matches, runner.name, rival.name)
                print(
                    f"\n[judge] {runner.name} vs {rival.name}: 勝率 {wr:.1%} ({len(prompt_records)} prompts, judge={judge.name})"
                )
            if hasattr(backend, "cost_usd"):
                print(
                    f"[judge] claude -p 呼び出し {backend.calls} 回、推定 ${backend.cost_usd:.2f} 相当"
                )
            bt = bradley_terry(matches)
            sections.append(
                (
                    f"Judge ペア比較({judge.name}、位置スワップ、{len(prompt_records)} prompts)",
                    md_table(
                        ["model", "BT score", "vs myllm 勝率"],
                        [
                            [m, s, win_rate(matches, m, runner.name)]
                            for m, s in sorted(bt.items(), key=lambda kv: -kv[1])
                        ],
                    ),
                )
            )
            sections.append(("Judge バイアス分析(位置・長さ)", bias_report_markdown(pairs)))
            data["judge"] = {
                "config": {"judge": judge.name, "seed": base_seed, **gen_cfg},
                "matches": [vars(m) for m in matches],
                "bradley_terry": bt,
                "pairs": [p.to_dict() for p in pairs],
            }

    # ---- 4. 検証可能タスク(Phase 10、任意) ----
    if args.reasoning is not None:
        from myllm.posttrain.reasoning_eval import evaluate_reasoning
        from myllm.posttrain.sft_dataset import iter_jsonl
        from myllm.posttrain.tasks.base import ReasoningTask

        rtasks = [ReasoningTask.from_dict(r) for r in iter_jsonl([PROJECT_ROOT / args.reasoning])]
        if args.reasoning_limit:
            rtasks = rtasks[: args.reasoning_limit]
        t0 = time.perf_counter()
        print(f"\n[reasoning] {len(rtasks)} 問(greedy)")
        rres = evaluate_reasoning(model, tok, rtasks, progress_every=200)
        summary = rres["summary"]
        for cat, s_ in sorted(summary.items()):
            print(
                f"  {cat:<12} acc {s_['accuracy']:6.1%}  format {s_['format_rate']:6.1%}  "
                f"tokens {s_['mean_tokens']:6.1f}  (n={s_['n']})"
            )
        sections.append(
            (
                f"検証可能タスク(held-out、greedy、{time.perf_counter() - t0:.0f}s)",
                md_table(
                    ["category", "n", "accuracy", "format", "mean tokens"],
                    [
                        [
                            c,
                            v["n"],
                            f"{v['accuracy']:.1%}",
                            f"{v['format_rate']:.1%}",
                            v["mean_tokens"],
                        ]
                        for c, v in sorted(summary.items())
                    ],
                ),
            )
        )
        data["reasoning"] = rres

    out_dir = exp.path / "eval" / datetime.now().strftime("%Y%m%d_%H%M%S")
    md_path, _ = save_report(out_dir, build_report(exp.path.name, sections), data)
    print(f"\nSaved: {md_path}")


if __name__ == "__main__":
    main()
