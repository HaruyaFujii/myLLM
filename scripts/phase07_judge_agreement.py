"""保存済みのペア(eval.json の judge.pairs)を別の Judge で判定し直し、Judge 同士の一致率を出す(Phase 7 の実験)。

eval.py が生成した応答ペアはそのまま使う(生成し直さない)ので、Judge だけを変えた比較になる。
判定は CachedBackend 経由なので、同じ Judge で再実行しても二度払わない。

uv run python scripts/phase07_judge_agreement.py --eval experiments/xxx/eval/<日時>/eval.json --judge claude-code
uv run python scripts/phase07_judge_agreement.py --eval ... --judge ollama        # v1.0 完了後(27B は学習中に動かせない)
uv run python scripts/phase07_judge_agreement.py --eval ... --report-only        # 判定済みのファイルから表だけ作る

出力(eval.json と同じディレクトリ):judge_<Judge 名>.json(判定と理由)、judge_agreement.md(一致率の表)。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.utils.paths import PROJECT_ROOT, configure_caches  # noqa: E402

configure_caches()

import yaml  # noqa: E402

from myllm.evaluation.agreement import agreement_report_markdown  # noqa: E402
from myllm.evaluation.bias import PairRecord, group_by_rival  # noqa: E402
from myllm.evaluation.judge.base import LLMJudge  # noqa: E402
from myllm.evaluation.judge.debias import compare_both_orders  # noqa: E402
from myllm.evaluation.judge.factory import JUDGE_KINDS, build_judge  # noqa: E402

JUDGE_FILE_PREFIX = "judge_"


def safe_name(judge_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", judge_name)


def judge_pairs(judge: LLMJudge, pairs: list[PairRecord], out_path: Path) -> list[str]:
    """全ペアを両順序で判定し、判定と理由を out_path に保存。final の列を返す。"""
    rows = []
    t0 = time.perf_counter()
    for i, p in enumerate(pairs):
        v = compare_both_orders(judge, p.prompt, p.a, p.b)
        rows.append(
            {
                "prompt_id": p.prompt_id,
                "b_model": p.b_model,
                "first": v.first.winner,
                "second": v.second.winner,
                "final": v.final.winner,
                "first_confidence": v.first.confidence,
                "second_confidence": v.second.confidence,
                "first_reason": v.first.reason,
                "second_reason": v.second.reason,
            }
        )
        if (i + 1) % 10 == 0 or i + 1 == len(pairs):
            print(f"  {i + 1}/{len(pairs)} pairs  ({time.perf_counter() - t0:.0f}s)", flush=True)
    out_path.write_text(
        json.dumps({"judge": judge.name, "pairs": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return [r["final"] for r in rows]


def collect_verdicts(eval_json: Path, pairs: list[PairRecord]) -> dict[str, list[str]]:
    """eval.json の元の Judge と、同じディレクトリの judge_*.json を集める(ペア順が同じことを確認)。"""
    data = json.loads(eval_json.read_text(encoding="utf-8"))
    original = data["judge"].get("config", {}).get("judge", "original")
    verdicts: dict[str, list[str]] = {original: [p.final for p in pairs]}
    keys = [(p.prompt_id, p.b_model) for p in pairs]
    for path in sorted(eval_json.parent.glob(f"{JUDGE_FILE_PREFIX}*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        if [(r["prompt_id"], r["b_model"]) for r in d["pairs"]] != keys:
            print(f"  skip {path.name}: ペアの並びが eval.json と違う")
            continue
        verdicts[d["judge"]] = [r["final"] for r in d["pairs"]]
    return verdicts


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--eval", type=Path, required=True, help="eval.json のパス")
    parser.add_argument("--judge", choices=list(JUDGE_KINDS), default=None)
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "eval" / "default.yaml"
    )
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only and args.judge is None:
        parser.error("--judge か --report-only を指定する")

    eval_json = args.eval if args.eval.is_absolute() else PROJECT_ROOT / args.eval
    data = json.loads(eval_json.read_text(encoding="utf-8"))
    pairs = [PairRecord.from_dict(p) for p in data.get("judge", {}).get("pairs", [])]
    if not pairs:
        raise SystemExit(f"{eval_json} に judge.pairs がない")
    jcfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))["judge"]

    if not args.report_only:
        judge, backend = build_judge(args.judge, jcfg, PROJECT_ROOT)
        out_path = eval_json.parent / f"{JUDGE_FILE_PREFIX}{safe_name(judge.name)}.json"
        print(f"judge: {judge.name}  pairs: {len(pairs)}  → {out_path.name}")
        judge_pairs(judge, pairs, out_path)
        cost = getattr(backend, "cost_usd", None)
        if cost is not None:
            print(f"  claude -p 呼び出し {backend.calls} 回、推定 ${cost:.2f} 相当")

    verdicts = collect_verdicts(eval_json, pairs)
    sections = [
        "# Judge の一致率",
        "",
        f"入力: `{eval_json}`",
        "",
        "## 全ペア",
        "",
        agreement_report_markdown(verdicts),
    ]
    for rival in group_by_rival(pairs):
        idx = [i for i, p in enumerate(pairs) if p.b_model == rival]
        sub = {name: [v[i] for i in idx] for name, v in verdicts.items()}
        sections += [
            "",
            f"## a = {pairs[0].a_model}, b = {rival}",
            "",
            agreement_report_markdown(sub),
        ]
    md = "\n".join(sections) + "\n"
    out_md = eval_json.parent / "judge_agreement.md"
    out_md.write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()
