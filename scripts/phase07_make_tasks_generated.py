"""Phase 7:プログラムで生成できる 2 カテゴリのプローブタスクを作る。

- arithmetic(exact, en, 200 問):1〜3 桁の加減乗。乱数 seed=0 で重複なく生成する。
- ja_grammar(mc, ja, 100 問):助詞(50 問)と活用・時制(50 問)の穴埋め 4 択。
  各テンプレートは「4 択のうち提示した 3 つの誤答が明確に不自然になる」よう
  動詞の種類・格助詞の慣用・文脈の副詞(昨日・明日・今 など)を選んで手作りしてある
  (例:方向の「に/へ」、場所の「で/に」の両立は避け、へ は誤答としてのみ使う)。

使い方:
    uv run python scripts/phase07_make_tasks_generated.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myllm.evaluation.tasks.base import Task, load_tasks, save_tasks  # noqa: E402
from myllm.utils.paths import PROJECT_ROOT  # noqa: E402

OUT_DIR = PROJECT_ROOT / "myllm" / "evaluation" / "tasks" / "data"
ARITH_PATH = OUT_DIR / "arithmetic.jsonl"
JA_GRAMMAR_PATH = OUT_DIR / "ja_grammar.jsonl"

# ============================================================
# 1. arithmetic
# ============================================================

# (演算, a の桁数, b の桁数, 問題数, meta.digits)
_ARITH_SPECS: list[tuple[str, int, int, int, int]] = [
    ("add", 1, 1, 40, 1),
    ("add", 2, 2, 40, 2),
    ("sub", 2, 2, 40, 2),  # a >= b(結果が非負になるよう生成)
    ("mul", 1, 1, 40, 1),
    ("mul", 2, 1, 20, 2),
    ("add", 3, 3, 20, 3),
]
_OP_SYMBOL = {"add": "+", "sub": "-", "mul": "*"}


def _digit_range(n_digits: int) -> tuple[int, int]:
    """n_digits 桁の整数がとりうる範囲。1 桁は 0〜9 とする。"""
    if n_digits == 1:
        return 0, 9
    return 10 ** (n_digits - 1), 10**n_digits - 1


def _compute(op: str, a: int, b: int) -> int:
    if op == "add":
        return a + b
    if op == "sub":
        return a - b
    if op == "mul":
        return a * b
    raise ValueError(f"未知の演算: {op}")


def make_arithmetic_tasks(seed: int = 0) -> list[Task]:
    """_ARITH_SPECS の内訳に従って 200 問の四則演算タスクを生成する(重複なし)。"""
    rng = random.Random(seed)
    seen: set[tuple[str, int, int]] = set()
    tasks: list[Task] = []
    idx = 1
    for op, digits_a, digits_b, count, digits_field in _ARITH_SPECS:
        a_lo, a_hi = _digit_range(digits_a)
        b_lo, b_hi = _digit_range(digits_b)
        if op == "sub":
            max_answer = a_hi - b_lo
        elif op == "mul":
            max_answer = a_hi * b_hi
        else:
            max_answer = a_hi + b_hi
        max_tokens = len(str(max_answer)) + 3

        made = 0
        attempts = 0
        max_attempts = count * 2000
        while made < count:
            attempts += 1
            if attempts > max_attempts:
                raise RuntimeError(
                    f"{op} digits={digits_field}: ユニークな問題を {count} 問生成できません"
                )
            a = rng.randint(a_lo, a_hi)
            b = rng.randint(b_lo, b_hi)
            if op == "sub" and a < b:
                continue
            key = (op, a, b)
            if key in seen:
                continue
            seen.add(key)
            tasks.append(
                Task(
                    id=f"arith_{idx:04d}",
                    category="arithmetic",
                    lang="en",
                    kind="exact",
                    prompt=f"{a} {_OP_SYMBOL[op]} {b} = ",
                    answer=str(_compute(op, a, b)),
                    meta={"max_tokens": max_tokens, "op": op, "digits": digits_field},
                )
            )
            idx += 1
            made += 1
    return tasks


# ============================================================
# 2. ja_grammar
# ============================================================

# --- 2a. 助詞(50 問) ---
# 各要素: (blank 直前までの文, blank 直後の続き, 正解の助詞, 誤答の助詞 3 つ)
# 誤答は「その動詞・文脈では明確に不自然になる」ものだけを選んでいる
# (例:に/へ、で/に のように両方成立しうる組み合わせは同じ選択肢に入れない)。
_PARTICLE_ITEMS: list[tuple[str, str, str, tuple[str, str, str]]] = [
    # -- を(他動詞の目的語)--
    ("私はコーヒー", "飲みます。", "を", ("が", "に", "で")),
    ("私は水", "飲みます。", "を", ("が", "に", "で")),
    ("私はパン", "食べます。", "を", ("が", "に", "で")),
    ("私はりんご", "食べます。", "を", ("が", "に", "へ")),
    ("私は本", "読みます。", "を", ("が", "に", "で")),
    ("私は新聞", "読みます。", "を", ("が", "に", "で")),
    ("私は手紙", "書きます。", "を", ("が", "に", "で")),
    ("私はレポート", "書きます。", "を", ("が", "に", "へ")),
    ("私は車", "買います。", "を", ("が", "に", "で")),
    ("私は花", "買います。", "を", ("が", "に", "で")),
    ("私は手", "洗います。", "を", ("が", "に", "で")),
    ("私はシャツ", "洗います。", "を", ("が", "に", "で")),
    ("私は料理", "作ります。", "を", ("が", "に", "で")),
    ("私は部屋", "掃除します。", "を", ("が", "に", "で")),
    # -- が(好き・わかる・上手 などの対象、存在文の主語)--
    ("私は音楽", "好きです。", "が", ("を", "に", "で")),
    ("私は犬", "好きです。", "が", ("を", "に", "で")),
    ("私はスポーツ", "好きです。", "が", ("を", "に", "で")),
    ("私は日本語", "わかります。", "が", ("を", "に", "で")),
    ("私は意味", "わかります。", "が", ("を", "に", "で")),
    ("私はテニス", "上手です。", "が", ("を", "に", "で")),
    ("私は絵", "上手です。", "が", ("を", "に", "で")),
    # (で だと「本であります」= 古風な である+ます の連結と衝突するため へ にする)
    ("机の上に本", "あります。", "が", ("を", "に", "へ")),
    ("テーブルの上にペン", "あります。", "が", ("を", "に", "へ")),
    ("庭に犬", "います。", "が", ("を", "に", "で")),
    # -- に(受け取り手、時の一点、乗り物の対象)--
    ("私は友達", "プレゼントをあげます。", "に", ("を", "で", "から")),
    ("私は弟", "日本語を教えます。", "に", ("を", "で", "から")),
    ("私は先生", "本を貸します。", "に", ("を", "で", "から")),
    ("私は子供", "写真を見せます。", "に", ("を", "で", "から")),
    ("私は毎朝7時", "起きます。", "に", ("を", "が", "で")),
    ("彼は3月", "生まれました。", "に", ("を", "が", "で")),
    # (が だと「月曜日があります」= 主語が逆転しても解釈できてしまうため から にする)
    ("テストは来週の月曜日", "あります。", "に", ("を", "から", "へ")),
    ("私は電車", "乗ります。", "に", ("を", "で", "が")),
    # -- で(動作の場所、道具・材料)--
    # (図書館だと「図書館を勉強します」=「図書館学を勉強する」の意味で成立してしまうため教室にする)
    ("私は教室", "勉強します。", "で", ("を", "と", "に")),
    ("子供たちは公園", "遊びます。", "で", ("を", "と", "に")),
    ("彼は会社", "働きます。", "で", ("を", "と", "に")),
    ("私はレストラン", "食事をします。", "で", ("を", "と", "に")),
    ("私は鉛筆", "字を書きます。", "で", ("を", "に", "と")),
    ("彼はナイフ", "りんごを切ります。", "で", ("を", "に", "と")),
    ("私たちはバス", "学校へ行きます。", "で", ("を", "に", "と")),
    ("母は小麦粉", "パンを作ります。", "で", ("を", "に", "と")),
    # -- と(同伴の「一緒に」、引用)--
    ("私は妹", "一緒に映画を見ます。", "と", ("に", "で", "から")),
    ("彼は友達", "一緒に旅行します。", "と", ("に", "で", "から")),
    ("私たちは家族", "一緒に食事をします。", "と", ("に", "で", "から")),
    ("田中さんは同僚", "一緒に働いています。", "と", ("に", "で", "から")),
    ("彼は「はい」", "答えました。", "と", ("に", "で", "が")),
    ("彼女は「ありがとう」", "言いました。", "と", ("に", "で", "が")),
    # -- から/まで(「から...まで」で対にして に との両立を避ける)--
    ("図書館は朝9時", "夜7時まで開いています。", "から", ("に", "を", "で")),
    ("この店は10時", "夜9時まで営業しています。", "から", ("に", "を", "で")),
    ("会議は月曜日から金曜日", "続きます。", "まで", ("に", "を", "で")),
    ("セールは土曜日から日曜日", "続きます。", "まで", ("に", "を", "で")),
]


def _particle_task(id_num: int, item: tuple[str, str, str, tuple[str, str, str]]) -> Task:
    prefix, ending, correct, distractors = item
    choices = tuple([correct + ending, *(d + ending for d in distractors)])
    return Task(
        id=f"jag_{id_num:04d}",
        category="ja_grammar",
        lang="ja",
        kind="mc",
        prompt=prefix,
        answer=choices[0],
        choices=choices,
    )


# --- 2b. 活用・時制(50 問) ---
# 見出し語: (ます形, ました形, ません形, ています/でいます形)
_VERB_FORMS: dict[str, tuple[str, str, str, str]] = {
    "食べる": ("食べます", "食べました", "食べません", "食べています"),
    "飲む": ("飲みます", "飲みました", "飲みません", "飲んでいます"),
    "読む": ("読みます", "読みました", "読みません", "読んでいます"),
    "書く": ("書きます", "書きました", "書きません", "書いています"),
    "見る": ("見ます", "見ました", "見ません", "見ています"),
    "買う": ("買います", "買いました", "買いません", "買っています"),
    "作る": ("作ります", "作りました", "作りません", "作っています"),
    "洗う": ("洗います", "洗いました", "洗いません", "洗っています"),
    "勉強する": ("勉強します", "勉強しました", "勉強しません", "勉強しています"),
    "掃除する": ("掃除します", "掃除しました", "掃除しません", "掃除しています"),
    "聞く": ("聞きます", "聞きました", "聞きません", "聞いています"),
    "使う": ("使います", "使いました", "使いません", "使っています"),
}
_OBJ1: dict[str, str] = {
    "食べる": "ご飯",
    "飲む": "水",
    "読む": "本",
    "書く": "手紙",
    "見る": "テレビ",
    "買う": "服",
    "作る": "料理",
    "洗う": "皿",
    "勉強する": "日本語",
    "掃除する": "部屋",
    "聞く": "音楽",
    "使う": "パソコン",
}
_OBJ2: dict[str, str] = {
    "食べる": "パン",
    "飲む": "コーヒー",
    "読む": "新聞",
    "書く": "レポート",
    "見る": "映画",
    "買う": "本",
    "作る": "ケーキ",
    "洗う": "車",
    "勉強する": "数学",
    "掃除する": "教室",
    "聞く": "ニュース",
    "使う": "辞書",
}
# 先週(過去)・来週(未来)で語彙を変えつつ同じ時制対比を作る追加分
_T4_VERBS = ["食べる", "飲む", "読む", "書く", "見る", "買う", "作る"]  # 先週 -> ました
_T5_VERBS = ["洗う", "勉強する", "掃除する", "聞く", "使う", "食べる", "飲む"]  # 来週 -> ます

# forms のインデックス: 0=ます, 1=ました, 2=ません, 3=ています
_MASU, _MASHITA, _MASEN, _TEIMASU = 0, 1, 2, 3


def _conj_choices(forms: tuple[str, str, str, str], correct_idx: int) -> tuple[str, str, str, str]:
    """正解を先頭にし、残りは ました・ます・ません・ています の順で並べる。"""
    masu, mashita, masen, teimasu = forms
    canonical = (mashita, masu, masen, teimasu)
    correct = forms[correct_idx]
    rest = [v for v in canonical if v != correct]
    return (correct, *rest)


def _conjugation_task(
    id_num: int, prefix: str, forms: tuple[str, str, str, str], correct_idx: int
) -> Task:
    choices = tuple(f"を{v}。" for v in _conj_choices(forms, correct_idx))
    return Task(
        id=f"jag_{id_num:04d}",
        category="ja_grammar",
        lang="ja",
        kind="mc",
        prompt=prefix,
        answer=choices[0],
        choices=choices,
    )


def make_ja_grammar_tasks() -> list[Task]:
    """助詞 50 問 + 活用・時制 50 問、計 100 問の ja_grammar タスクを生成する。"""
    tasks: list[Task] = []
    idx = 1

    for item in _PARTICLE_ITEMS:
        tasks.append(_particle_task(idx, item))
        idx += 1

    for verb, forms in _VERB_FORMS.items():
        obj1 = _OBJ1[verb]
        tasks.append(_conjugation_task(idx, f"昨日、私は{obj1}", forms, _MASHITA))
        idx += 1
        tasks.append(_conjugation_task(idx, f"明日、私は{obj1}", forms, _MASU))
        idx += 1
        tasks.append(_conjugation_task(idx, f"今、私はちょうど{obj1}", forms, _TEIMASU))
        idx += 1
    for verb in _T4_VERBS:
        obj2 = _OBJ2[verb]
        tasks.append(_conjugation_task(idx, f"先週、私は{obj2}", _VERB_FORMS[verb], _MASHITA))
        idx += 1
    for verb in _T5_VERBS:
        obj2 = _OBJ2[verb]
        tasks.append(_conjugation_task(idx, f"来週、私は{obj2}", _VERB_FORMS[verb], _MASU))
        idx += 1

    prompts = [t.prompt for t in tasks]
    assert len(set(prompts)) == len(prompts), "ja_grammar に重複した prompt がある"
    return tasks


# ============================================================
# 実行
# ============================================================


def _sample(tasks: list[Task], k: int = 5) -> list[Task]:
    """診断用に均等な間隔で k 件だけ取り出す。"""
    if len(tasks) <= k:
        return tasks
    step = len(tasks) / k
    return [tasks[int(i * step)] for i in range(k)]


def main() -> None:
    arith_tasks = make_arithmetic_tasks(seed=0)
    assert len(arith_tasks) == 200
    save_tasks(arith_tasks, ARITH_PATH)
    arith_loaded = load_tasks(ARITH_PATH)
    assert len(arith_loaded) == len(arith_tasks)

    ja_tasks = make_ja_grammar_tasks()
    assert len(ja_tasks) == 100
    save_tasks(ja_tasks, JA_GRAMMAR_PATH)
    ja_loaded = load_tasks(JA_GRAMMAR_PATH)
    assert len(ja_loaded) == len(ja_tasks)

    print(f"arithmetic: {len(arith_loaded)} 問 -> {ARITH_PATH}")
    for t in _sample(arith_loaded):
        print(f"  [{t.id}] {t.prompt!r} -> {t.answer!r}  meta={t.meta}")

    print(f"ja_grammar: {len(ja_loaded)} 問 -> {JA_GRAMMAR_PATH}")
    for t in _sample(ja_loaded):
        print(f"  [{t.id}] {t.prompt!r} -> {t.answer!r}  choices={t.choices}")


if __name__ == "__main__":
    main()
