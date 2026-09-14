"""AI フィードバックによる選好ラベル付け(Phase 9、RLAIF)。

サンプル({"id", "messages", "responses": [...]})から応答のペアを選び、Constitution を差し込んだ Judge に
どちらが原則に沿うかを判定させ、(prompt, chosen, rejected) を作る。

位置スワップ(`swap=True`)は 1 ペアに 2 回問い合わせ、食い違えば捨てる(引き分けは選好にならない)。
Judge 呼び出しが半分で済む `swap=False` では、A/B の位置を乱数で決めて 1 回だけ聞く
(位置バイアスは個々のラベルに残るが、データ全体では相殺される。Phase 7 §5.1 で測った通り 27B の
先頭有利率は +0.5〜1 ポイント程度)。27B は 1 回 13 秒なので、1 万ペアなら swap あり 3 日、なしで 1.5 日。
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from itertools import combinations
from pathlib import Path

import numpy as np

from myllm.evaluation.judge.base import Judge, JudgeOutputError
from myllm.evaluation.judge.debias import compare_both_orders, flip_winner
from myllm.posttrain.chat_template import Message, render


def prompt_text(messages: list[Message]) -> str:
    """Judge に見せるプロンプト:会話をテンプレート無しの読みやすい形にする。"""
    return "\n".join(f"[{m['role']}] {m['content']}" for m in messages)


def choose_pairs(
    n_responses: int, pairs_per_prompt: int, rng: np.random.Generator
) -> list[tuple[int, int]]:
    """応答 n 個から比較するペアを選ぶ。全組み合わせ以下なら重複なくランダムに。"""
    all_pairs = list(combinations(range(n_responses), 2))
    if pairs_per_prompt >= len(all_pairs):
        return all_pairs
    idx = rng.choice(len(all_pairs), size=pairs_per_prompt, replace=False)
    return [all_pairs[i] for i in sorted(idx)]


def label_prompt(
    judge: Judge,
    row: dict,
    pairs_per_prompt: int,
    swap: bool,
    rng: np.random.Generator,
    stats: Counter | None = None,
) -> list[dict]:
    """1 プロンプト分の選好ペアを返す(引き分け・位置依存のペアは含めない)。

    stats を渡すと、捨てたペアの内訳を数える。これが無いと「生存率 39%」しか分からず、
    **本番でスワップを省略してよいか(位置依存が何%か)を判断できない**。
    キャッシュから後付けで復元しようとしても、同一応答のペアがキャッシュに当たって
    行が欠けるため再構成できない(2026-09-14 に実際に失敗した)。
    """
    messages: list[Message] = row["messages"]
    responses: list[str] = row["responses"]
    prompt = prompt_text(messages)
    out = []
    for i, j in choose_pairs(len(responses), pairs_per_prompt, rng):
        try:
            out.append(_label_one(judge, prompt, messages, row, responses, i, j, swap, rng, stats))
        except JudgeOutputError as e:
            # 1 ペアの解釈失敗で 1.5 日の処理を落とさない。数だけ記録して次へ
            if stats is not None:
                stats["pairs"] += 1
                stats["unparseable"] += 1
            print(f"  [{row['id']}] ペア({i},{j})の判定を解釈できないので飛ばす: {e}", flush=True)
    return [p for p in out if p is not None]


def _label_one(
    judge: Judge,
    prompt: str,
    messages: list[Message],
    row: dict,
    responses: list[str],
    i: int,
    j: int,
    swap: bool,
    rng: np.random.Generator,
    stats: Counter | None,
) -> dict | None:
    """応答 i と j を比べて 1 ペア分の選好を返す。引き分け・位置依存なら None。"""
    a, b = responses[i], responses[j]
    if swap:
        verdict = compare_both_orders(judge, prompt, a, b)
        winner = verdict.final.winner
        confidence, reason = verdict.final.confidence, verdict.final.reason
        if stats is not None:
            stats["pairs"] += 1
            if verdict.position_dependent:
                stats["position_dependent"] += 1
                # 勝者そのものが逆転したか(tie ↔ 決着 の食い違いと区別する)
                if "tie" not in (verdict.first.winner, verdict.second.winner):
                    stats["reversal"] += 1
            elif winner == "tie":
                stats["both_tie"] += 1
            else:
                stats["decisive"] += 1
            # 先頭(スロット A)に見せた側が勝った回数。不偏なら pairs と同じになる
            score = {"a": 1.0, "tie": 0.5, "b": 0.0}
            stats["slot_a_wins"] += score[verdict.first.winner] + (
                1.0 - score[verdict.second.winner]
            )
    else:
        # 位置を乱数で決めて 1 回だけ聞く。b を先に見せたときは勝者を元の a/b に戻す
        flipped = bool(rng.integers(0, 2))
        pref = judge.compare(prompt, b, a) if flipped else judge.compare(prompt, a, b)
        winner = flip_winner(pref.winner) if flipped else pref.winner
        confidence, reason = pref.confidence, pref.reason
        if stats is not None:
            stats["pairs"] += 1
            stats["both_tie" if winner == "tie" else "decisive"] += 1
    if winner == "tie":
        return None
    chosen, rejected = (a, b) if winner == "a" else (b, a)
    return {
        "id": row["id"],
        "prompt": messages,
        "chosen": chosen,
        "rejected": rejected,
        "pair": [i, j],
        "judge": judge.name,
        "swap": swap,
        "confidence": confidence,
        "reason": reason,
    }


def label_to_jsonl(
    judge: Judge,
    samples: Iterable[dict],
    out_path: Path,
    pairs_per_prompt: int = 2,
    swap: bool = True,
    seed: int = 0,
    limit: int | None = None,
    progress_every: int = 10,
) -> tuple[int, int]:
    """samples を順にラベル付けして out_path に追記する。処理済みの id は飛ばす。戻り値は (処理したプロンプト数, 書いたペア数)。

    **処理済みの記録は出力 JSONL ではなく別ファイル(`*.done.txt`)に持つ。** 全ペアが引き分けだった
    プロンプトは JSONL に 1 行も書かれないので、出力だけを見ると「未処理」に見えて再判定してしまう
    (パイロットで 100 件中 45 件を二度判定した。1 回 16 秒なので本番では無視できない)。
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_path = out_path.with_suffix(".done.txt")
    done: set[str] = set()
    if done_path.exists():
        done = {
            line.strip()
            for line in done_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    elif out_path.exists():
        # 旧形式からの移行:JSONL にある id だけは確実に処理済み
        with out_path.open(encoding="utf-8") as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    rng = np.random.default_rng(seed)
    stats: Counter = Counter()
    stats_path = out_path.with_suffix(".stats.json")
    n_prompts = n_pairs = 0
    with out_path.open("a", encoding="utf-8") as f, done_path.open("a", encoding="utf-8") as df:
        for i, row in enumerate(samples):
            if limit is not None and i >= limit:
                break
            if row["id"] in done:
                continue
            for pair in label_prompt(judge, row, pairs_per_prompt, swap, rng, stats):
                f.write(json.dumps(pair, ensure_ascii=False) + "\n")
                n_pairs += 1
            f.flush()
            # ペアが 1 つも残らなくてもここに書く(これが再判定を防ぐ)
            df.write(row["id"] + "\n")
            df.flush()
            n_prompts += 1
            if progress_every and n_prompts % progress_every == 0:
                print(f"  {n_prompts} prompts → {n_pairs} pairs  {format_stats(stats)}", flush=True)
                write_stats(stats_path, stats, swap)
    write_stats(stats_path, stats, swap)
    return n_prompts, n_pairs


def stats_summary(stats: Counter, swap: bool) -> dict:
    """捨てたペアの内訳。position_dependent が高いほどスワップを省略できない。"""
    n = stats.get("pairs", 0)
    if n == 0:
        return {"pairs": 0}
    out = {
        "pairs": n,
        "swap": swap,
        "decisive": stats["decisive"],
        "both_tie": stats["both_tie"],
        "decisive_rate": stats["decisive"] / n,
        "both_tie_rate": stats["both_tie"] / n,
    }
    if swap:
        out |= {
            "position_dependent": stats["position_dependent"],
            "position_dependent_rate": stats["position_dependent"] / n,
            "reversal": stats["reversal"],
            "reversal_rate": stats["reversal"] / n,
            "first_slot_win_rate": stats["slot_a_wins"] / (2 * n),
        }
    return out


def format_stats(stats: Counter) -> str:
    n = stats.get("pairs", 0)
    if not n:
        return ""
    parts = [f"決着 {stats['decisive'] / n:.0%}", f"両方引分 {stats['both_tie'] / n:.0%}"]
    if stats.get("position_dependent"):
        parts.append(f"位置依存 {stats['position_dependent'] / n:.0%}")
    return "(" + " / ".join(parts) + ")"


def write_stats(path: Path, stats: Counter, swap: bool) -> None:
    path.write_text(
        json.dumps(stats_summary(stats, swap), ensure_ascii=False, indent=2), encoding="utf-8"
    )


__all__ = ["choose_pairs", "label_prompt", "label_to_jsonl", "prompt_text", "render"]
