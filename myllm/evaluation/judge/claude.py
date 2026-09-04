"""Claude API をバックエンドにする Judge(任意。CLAUDE.md §8)。

- 認証は環境変数 ANTHROPIC_API_KEY(または `ant auth login` のプロファイル)。コードにキーは書かない。
- 既定モデルは claude-opus-5。判定 1 回あたり入力 1〜2K トークン程度なので、1,000 件で概ね数ドル。
  安く済ませたいときは config の claude_model を claude-sonnet-5 / claude-haiku-4-5 に変える(ユーザーの判断)。
- Claude Opus 5 は既定で adaptive thinking が有効。判定は短い JSON なので effort は "medium" にしている。
- 安全分類器による拒否(stop_reason == "refusal")に備えて、サーバ側フォールバック(既定ルーティング)を有効にしてある。
- 必ず `CachedBackend` で包んで使う(同じ問い合わせを二度払わない)。
"""

from __future__ import annotations

import os

DEFAULT_MODEL = "claude-opus-5"


class ClaudeBackend:
    def __init__(
        self,
        model: str | None = None,
        max_tokens: int = 2048,
        effort: str = "medium",
        timeout: float = 120.0,
    ) -> None:
        import anthropic

        self.model = model or DEFAULT_MODEL
        self.name = f"claude/{self.model}"
        self.max_tokens = max_tokens
        self.effort = effort
        self.client = anthropic.Anthropic(timeout=timeout, max_retries=3)

    @staticmethod
    def credentials_available() -> bool:
        """API キーかトークンが環境にあるか(プロファイル認証は SDK が自動で拾うため、ここでは環境変数のみ見る)。"""
        return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))

    def complete(self, system: str, user: str, temperature: float = 0.0) -> str:
        import anthropic

        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": self.effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.RateLimitError as e:
            raise RuntimeError(f"Claude API のレート制限: {e.message}") from e
        except anthropic.APIStatusError as e:
            raise RuntimeError(f"Claude API エラー {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise RuntimeError("Claude API に接続できない") from e
        if response.stop_reason == "refusal":
            detail = getattr(response, "stop_details", None)
            raise RuntimeError(f"Claude が判定を拒否した: {getattr(detail, 'category', None)}")
        return "".join(block.text for block in response.content if block.type == "text")
