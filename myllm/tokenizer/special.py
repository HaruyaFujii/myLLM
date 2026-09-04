"""特殊トークンの定義。

BPE の語彙(バイト 256 個 + マージ)の **後ろ** に連番で置く。
Phase 3 で予約しておき、Phase 8(チャット)、Phase 10(思考)、Phase 12(ツール)で使う。
未使用の reserved 枠を持たせておくのは、後から語彙を変えると Embedding の形が変わり
学習済みモデルと互換性が壊れるため。
"""

from __future__ import annotations

ENDOFTEXT = "<|endoftext|>"  # 文書の境界。事前学習データの文書間に挟む
PAD = "<|pad|>"  # バッチの長さ合わせ。loss からは除外する
IM_START = "<|im_start|>"  # チャットの発話開始(ChatML 形式)
IM_END = "<|im_end|>"  # チャットの発話終了
THINK_START = "<|think|>"  # 思考(推論過程)の開始
THINK_END = "<|/think|>"
TOOL_CALL_START = "<|tool_call|>"  # ツール呼び出し(JSON)の開始
TOOL_CALL_END = "<|/tool_call|>"

N_RESERVED = 32
RESERVED = [f"<|reserved_{i:02d}|>" for i in range(N_RESERVED)]

# この順序で ID を振る。順序を変えると既存モデルと互換性がなくなるので変更禁止。
SPECIAL_TOKENS: list[str] = [
    ENDOFTEXT,
    PAD,
    IM_START,
    IM_END,
    THINK_START,
    THINK_END,
    TOOL_CALL_START,
    TOOL_CALL_END,
    *RESERVED,
]


def special_token_ids(base_vocab_size: int) -> dict[str, int]:
    """BPE 語彙サイズの直後から連番で ID を割り当てる。"""
    return {tok: base_vocab_size + i for i, tok in enumerate(SPECIAL_TOKENS)}
