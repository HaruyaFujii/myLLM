"""Phase 10:検証可能報酬とグループ相対アドバンテージ。"""

from __future__ import annotations

import numpy as np

from myllm.posttrain.rewards import combined_reward, correctness_reward, group_advantages
from myllm.tokenizer.special import THINK_END, THINK_START


def test_correctness_reads_answer_outside_think_tags() -> None:
    assert correctness_reward(f"{THINK_START}3 + 5 = 8{THINK_END}68", "68") == 1.0
    assert correctness_reward(f"{THINK_START}3 + 5 = 8{THINK_END}67", "68") == 0.0
    # 思考の中に正解が書いてあっても、最終回答が違えば 0(思考文を見て採点しない)
    assert correctness_reward(f"{THINK_START}答えは 68{THINK_END}69", "68") == 0.0
    # タグなしでも回答は拾う(正誤は取れる。形式は別に罰する)
    assert correctness_reward("68", "68") == 1.0
    assert correctness_reward("６８。", "68") == 1.0


def test_combined_reward_adds_format_with_weight() -> None:
    well = f"{THINK_START}x{THINK_END}68"
    assert combined_reward(well, "68", 0.5) == (1.5, 1.0, 1.0)
    assert combined_reward("68", "68", 0.5) == (1.25, 1.0, 0.5)  # タグなし → 形式 0.5
    assert combined_reward("", "68", 0.5) == (0.0, 0.0, 0.0)  # 空 → 回答が取れない
    assert combined_reward(well, "69", 0.0) == (0.0, 0.0, 1.0)


def test_group_advantages_are_relative_within_group() -> None:
    rewards = np.array([[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0], [1.5, 1.5, 0.5, 0.5]])
    adv = group_advantages(rewards)
    assert adv.shape == rewards.shape
    # 全員同じ報酬のグループは 0(学ぶ信号がない)
    assert np.allclose(adv[1], 0.0)
    # 各グループの平均 0、正解した方が正
    assert np.allclose(adv.mean(axis=1), 0.0, atol=1e-5)
    assert adv[0, 0] > 0 > adv[0, 1]
    assert np.allclose(adv[2], [1.0, 1.0, -1.0, -1.0], atol=1e-4)
    # 報酬を定数倍・平行移動してもアドバンテージは変わらない(相対評価)
    assert np.allclose(group_advantages(rewards * 3 + 7), adv, atol=1e-4)
