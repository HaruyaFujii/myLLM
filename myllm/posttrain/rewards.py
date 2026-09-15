"""検証可能報酬(RLVR、Phase 10)。

GRPO の報酬は Judge に頼らず、生成文から答えを取り出して正解と比べるだけで決まる。
  correctness : 最終回答が正解と一致すれば 1、それ以外 0(`verify_exact`。表記ゆれは正規化で吸収)
  format      : <|think|>…<|/think|>答え の形が守れていれば 1、回答だけ取れれば 0.5、取れなければ 0
合成報酬 = correctness + format_weight × format。形式報酬を足すのは、学習初期に正答が 1 つも
出ないグループ(全員 0 点)でも「形式が良い方」に勾配が立つようにするため。全員同じ報酬だと
アドバンテージが 0 になり、そのグループからは何も学べない(`group_advantages`)。
"""

from __future__ import annotations

import numpy as np

from myllm.posttrain.format import format_reward, parse
from myllm.posttrain.tasks.base import verify_exact

ADV_EPS = 1e-6  # 標準偏差ゼロのグループを 0 除算しないための下駄


def correctness_reward(text: str, answer: str) -> float:
    """生成文の最終回答(思考タグの外)が正解なら 1.0。"""
    return 1.0 if verify_exact(parse(text).answer, answer) else 0.0


def combined_reward(text: str, answer: str, format_weight: float) -> tuple[float, float, float]:
    """(合成報酬, 正誤, 形式) を返す。個別の値も学習曲線に出すために返す。"""
    correct = correctness_reward(text, answer)
    fmt = format_reward(text)
    return correct + format_weight * fmt, correct, fmt


REWARD_MODES = ("correct+format", "correct_only", "format_only", "short")


def reward_by_mode(
    mode: str, text: str, answer: str, n_tokens: int, format_weight: float, length_target: int
) -> tuple[float, float, float]:
    """報酬の切り替え(plan_10 の実験:形式のみ・正誤のみ・両方)。戻り値は (報酬, 正誤, 形式)。

    "short" は**配管の動作確認用**:応答が length_target トークン以下なら 1。自明に学べる報酬で
    応答長が動かなければ、勾配の経路(生成 → アドバンテージ → loss)のどこかが壊れている。
    """
    correct = correctness_reward(text, answer)
    fmt = format_reward(text)
    if mode == "correct+format":
        return correct + format_weight * fmt, correct, fmt
    if mode == "correct_only":
        return correct, correct, fmt
    if mode == "format_only":
        return fmt, correct, fmt
    if mode == "short":
        return (1.0 if n_tokens <= length_target else 0.0), correct, fmt
    raise ValueError(f"未知の reward mode: {mode}(候補 {REWARD_MODES})")


def group_advantages(rewards: np.ndarray) -> np.ndarray:
    """GRPO のアドバンテージ:グループ内で (r − 平均) / 標準偏差。

    rewards は (N, G):N 問 × G サンプル。同じ問題の G 本の中で相対評価するので、問題ごとの
    難しさ(基準値)が自動で引かれる(価値関数=critic を学習しなくてよい、というのが GRPO の要点)。
    全員同じ報酬のグループは標準偏差 0 → アドバンテージ 0(勾配が立たない)。
    """
    rewards = np.asarray(rewards, dtype=np.float32)
    if rewards.ndim != 2:
        raise ValueError(f"rewards は (N, G) の 2 次元: {rewards.shape}")
    mean = rewards.mean(axis=1, keepdims=True)
    std = rewards.std(axis=1, keepdims=True)
    return (rewards - mean) / (std + ADV_EPS)
