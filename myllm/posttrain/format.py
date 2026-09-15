"""思考タグつき応答の形式(Phase 10)。

    <|think|>ここに手順<|/think|>最終回答

なぜタグで囲むか:
  - **最終回答だけを機械的に取り出せる**。報酬(正誤)の計算に思考文が混ざらない。
  - 生成時に思考部分を隠せる(Phase 12 の推論サーバ)。
  - 形式そのものを報酬にできる(RLVR の format reward)。タグが閉じていない、回答が空、
    といった壊れ方を学習中に減らせる。

特殊トークンは Phase 3 で確保済み(`myllm/tokenizer/special.py` の THINK_START / THINK_END)。
"""

from __future__ import annotations

from dataclasses import dataclass

from myllm.tokenizer.special import THINK_END, THINK_START


@dataclass(frozen=True)
class ParsedResponse:
    thought: str
    answer: str
    well_formed: bool  # タグが 1 組だけ正しい順で現れ、回答が空でない


def render(thought: str, answer: str) -> str:
    """学習データ用に思考と回答を 1 本の文字列にする。"""
    return f"{THINK_START}{thought}{THINK_END}{answer}"


def parse(text: str) -> ParsedResponse:
    """生成文から思考と最終回答を取り出す。

    タグが壊れていても**回答らしきものは拾う**(報酬をゼロにするより、形式報酬で別に罰する方が
    学習の信号が細かくなる)。well_formed が形式報酬の判定に使う値。
    """
    n_start, n_end = text.count(THINK_START), text.count(THINK_END)
    if n_start == 1 and n_end == 1:
        head, _, rest = text.partition(THINK_START)
        thought, _, tail = rest.partition(THINK_END)
        answer = tail.strip()
        # タグの前に文字があるのも形式違反(思考から始めるべき)
        well = not head.strip() and bool(answer)
        return ParsedResponse(thought.strip(), answer, well)
    if n_end >= 1:
        # 閉じタグだけある/複数ある → 最後の閉じタグより後ろを回答とみなす
        answer = text.rsplit(THINK_END, 1)[1].strip()
        thought = text.rsplit(THINK_END, 1)[0].replace(THINK_START, "").strip()
        return ParsedResponse(thought, answer, False)
    # タグなし。全体を回答として扱う(思考せずに答えた場合)
    return ParsedResponse("", text.strip(), False)


def format_reward(text: str) -> float:
    """形式の報酬。1.0 = 正しく閉じたタグ + 空でない回答、0.5 = 回答は取れる、0.0 = 取れない。"""
    parsed = parse(text)
    if parsed.well_formed:
        return 1.0
    return 0.5 if parsed.answer else 0.0


def task_to_messages(prompt: str, thought: str, answer: str) -> list[dict[str, str]]:
    """検証可能タスク 1 問を SFT 用の会話(user → assistant)にする。

    system プロンプトは付けない。Phase 8 の SFT データ(user/assistant のみが大半)と形をそろえ、
    「問題文が来たら思考タグから始める」ことだけを学ばせる。
    """
    return [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": render(thought, answer)},
    ]
