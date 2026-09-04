"""チャット推論(Phase 8):会話履歴をテンプレート化して assistant の応答を生成する。"""

from __future__ import annotations

from myllm.inference.generate import generate_tokens
from myllm.posttrain.chat_template import Message, generation_prompt_ids
from myllm.tokenizer.bpe import BPETokenizer
from myllm.tokenizer.special import ENDOFTEXT, IM_END


def chat_reply(
    model,
    tok: BPETokenizer,
    messages: list[Message],
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float | None = 0.9,
) -> str:
    """messages(system / user / assistant …)に対する assistant の応答文字列を返す。"""
    prompt_ids = generation_prompt_ids(tok, messages)
    stop = {tok.special_tokens[IM_END], tok.special_tokens[ENDOFTEXT]}
    out = list(generate_tokens(model, prompt_ids, max_new_tokens, temperature, None, top_p, stop))
    return tok.decode(out).strip()
