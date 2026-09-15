"""Phase 8:チャットテンプレートと loss マスク、SFT データセット。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from myllm.posttrain.chat_template import generation_prompt_ids, render, tokenize_with_mask
from myllm.posttrain.sft_dataset import SFTDataset
from myllm.tokenizer.bpe import BPETokenizer
from myllm.tokenizer.special import IM_END, IM_START, THINK_END, THINK_START
from myllm.training.losses_mlx import IGNORE_INDEX

CONV = [
    {"role": "system", "content": "You are MyLLM."},
    {"role": "user", "content": "日本の首都は?"},
    {"role": "assistant", "content": "東京です。"},
    {"role": "user", "content": "Thanks!"},
    {"role": "assistant", "content": "You're welcome."},
]


@pytest.fixture(scope="module")
def tok() -> BPETokenizer:
    return BPETokenizer.train(
        "hello world 日本の首都は東京です。You are MyLLM. Thanks! You're welcome. " * 50,
        vocab_size=400,
    )


def test_render_and_generation_prompt() -> None:
    text = render(CONV[:3])
    assert text.startswith(f"{IM_START}system\nYou are MyLLM.{IM_END}\n")
    assert text.endswith(f"{IM_START}assistant\n東京です。{IM_END}\n")
    assert render(CONV[:2], add_generation_prompt=True).endswith(f"{IM_START}assistant\n")
    with pytest.raises(ValueError):
        render([{"role": "tool", "content": "x"}])


def test_mask_covers_only_assistant_and_its_im_end(tok: BPETokenizer) -> None:
    ids, mask = tokenize_with_mask(tok, CONV)
    assert len(ids) == len(mask)
    assert tok.decode(ids) == render(CONV)  # roundtrip
    im_end = tok.special_tokens[IM_END]
    # マスク 1 の部分を復号すると assistant の発話 + <|im_end|> だけ
    masked_text = tok.decode([i for i, m in zip(ids, mask, strict=True) if m == 1])
    assert masked_text == f"東京です。{IM_END}You're welcome.{IM_END}"
    # user の <|im_end|> はマスク 0、assistant の <|im_end|> はマスク 1
    ends = [m for i, m in zip(ids, mask, strict=True) if i == im_end]
    assert ends == [0, 0, 1, 0, 1]
    # 推論用プロンプトは学習列の接頭辞になっている
    gp = generation_prompt_ids(tok, CONV[:2])
    assert ids[: len(gp)] == gp


def test_sft_dataset_batches(tmp_path: Path, tok: BPETokenizer) -> None:
    path = tmp_path / "sft.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for i in range(5):
            f.write(json.dumps({"id": str(i), "messages": CONV}, ensure_ascii=False) + "\n")
        f.write(
            json.dumps({"id": "u", "messages": CONV[:2]}, ensure_ascii=False) + "\n"
        )  # assistant なし → 捨てる
    ds = SFTDataset.from_jsonl([path], tok, seq_len=64)
    assert len(ds) == 5 and ds.n_dropped == 1
    x, y = ds.sample_batch(3)
    assert x.shape == y.shape and x.shape[0] == 3 and x.shape[1] <= 64
    ya = np.array(y)
    # 正解は入力を 1 つずらしたもの(無視位置を除く)
    valid = ya != IGNORE_INDEX
    assert valid.sum() > 0
    ids_full, _ = tokenize_with_mask(tok, CONV)
    for b in range(3):
        row_valid = valid[b]
        assert all(ya[b, t] == ids_full[t + 1] for t in np.where(row_valid)[0])
    # 学習対象数はマスクの合計と一致
    assert ds.n_target_tokens == 5 * sum(
        tokenize_with_mask(tok, CONV, max_len=65)[1][1:]
    )  # seq_len + 1 で切られる
    # 状態の保存・復元
    st = ds.state()
    a = np.array(ds.sample_batch(2)[0])
    ds.load_state(st)
    np.testing.assert_array_equal(a, np.array(ds.sample_batch(2)[0]))


def test_truncation(tok: BPETokenizer) -> None:
    ids, mask = tokenize_with_mask(tok, CONV, max_len=10)
    assert len(ids) == 10 and len(mask) == 10


def test_think_tags_are_special_only_in_assistant(tok: BPETokenizer) -> None:
    """assistant の <|think|> は 1 トークン、user 側に書かれた同じ文字列は普通の文字になる。"""
    from myllm.posttrain.format import task_to_messages

    conv = task_to_messages("What is 2 + 3?", "2 + 3 = 5.", "5")
    conv[0]["content"] = f"{THINK_START}What is 2 + 3?"
    ids, mask = tokenize_with_mask(tok, conv)
    ts, te = tok.special_tokens[THINK_START], tok.special_tokens[THINK_END]
    assert ids.count(ts) == 1 and ids.count(te) == 1
    assert mask[ids.index(ts)] == 1 and mask[ids.index(te)] == 1
    assert tok.decode(ids) == render(conv)  # user 側の文字列も復号すれば元に戻る
    # 生成プロンプト(user まで)は思考タグを含まない
    gp = generation_prompt_ids(tok, conv[:1])
    assert ts not in gp
