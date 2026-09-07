"""Ollama をバックエンドにする(Judge 用の ChatBackend と、比較対象モデル用の LanguageModel)。

Ollama はローカルで LLM を動かすランタイム。HTTP API(既定 http://localhost:11434)に JSON を送る。
標準ライブラリだけで話す(追加依存なし)。Phase 7 で Qwen3.8-27B(Judge)、Qwen3.5-0.8B / 2B(比較対象)を使う。
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

DEFAULT_HOST = "http://localhost:11434"


def _post(host: str, path: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        f"{host}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def is_available(host: str = DEFAULT_HOST, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=timeout):
            return True
    except (urllib.error.URLError, OSError):
        return False


def list_models(host: str = DEFAULT_HOST) -> list[str]:
    with urllib.request.urlopen(f"{host}/api/tags", timeout=5.0) as resp:
        return [m["name"] for m in json.loads(resp.read())["models"]]


class OllamaBackend:
    """Judge 用。system + user を /api/chat に送り、応答本文を返す。"""

    def __init__(
        self, model: str, host: str = DEFAULT_HOST, timeout: float = 300.0, think: bool = False
    ) -> None:
        self.model = model
        self.host = host
        self.timeout = timeout
        self.think = think  # Qwen3 系の思考モード。判定では切る(速く・安定)
        self.name = f"ollama/{model}"

    def complete(self, system: str, user: str, temperature: float = 0.0) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "think": self.think,
            "options": {"temperature": temperature, "num_predict": 1024},
        }
        data = _post(self.host, "/api/chat", payload, self.timeout)
        return data["message"]["content"]


class OllamaRunner:
    """比較対象モデル用。log 確率は取れないので、多肢選択は記号を生成させて答えさせる。"""

    supports_logprobs = False

    def __init__(
        self,
        model: str,
        host: str = DEFAULT_HOST,
        timeout: float = 120.0,
        name: str | None = None,
        chat: bool = False,
    ) -> None:
        self.model = model
        self.host = host
        self.timeout = timeout
        self.chat = chat  # True なら /api/chat(指示に答えさせる。Phase 8 以降の比較)
        self.name = name or f"ollama/{model}"

    def logprob_continuation(self, prompt: str, continuation: str) -> float:
        raise NotImplementedError(
            "Ollama は任意の続きの log 確率を返さない。generate 経由の多肢選択を使う"
        )

    def generate(
        self, prompt: str, max_tokens: int = 32, temperature: float = 0.0, seed: int | None = None
    ) -> str:
        """chat=False は素の続き(MyLLM base と同じ条件)、True は指示への応答。seed を渡すと再現できる。"""
        options: dict = {"temperature": temperature, "num_predict": max_tokens}
        if seed is not None:
            options["seed"] = seed
        if self.chat:
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "think": False,
                "options": options,
            }
            return _post(self.host, "/api/chat", payload, self.timeout)["message"]["content"]
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "raw": True,
            "options": options,
        }
        return _post(self.host, "/api/generate", payload, self.timeout)["response"]

    def generate_choice(self, prompt: str, max_tokens: int = 8) -> str:
        """多肢選択の記号を答えさせる。Ollama の Qwen は instruct 版なので chat 形式で聞く(思考モードは切る)。"""
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,
            "options": {"temperature": 0.0, "num_predict": max_tokens},
        }
        return _post(self.host, "/api/chat", payload, self.timeout)["message"]["content"]


LETTERS = "ABCDEFGH"


def format_mc_prompt(prompt: str, choices: tuple[str, ...]) -> str:
    """記号選択式のプロンプト。生成で答えるモデル(log 確率が取れないもの)向け。"""
    lines = [prompt.rstrip(), ""]
    lines += [f"{LETTERS[i]}) {c.strip()}" for i, c in enumerate(choices)]
    lines += ["", "Answer with the letter only.", "Answer:"]
    return "\n".join(lines)


def parse_mc_letter(text: str, n_choices: int) -> int | None:
    m = re.search(r"\b([A-H])\b", text.strip().upper())
    if not m:
        return None
    idx = LETTERS.index(m.group(1))
    return idx if idx < n_choices else None
