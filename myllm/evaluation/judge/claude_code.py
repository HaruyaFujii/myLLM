"""Claude Code のヘッドレス実行(`claude -p`)をバックエンドにする Judge。

API キーを持たずに Claude Code のサブスクリプションで Claude を Judge に使う経路。
`claude.py`(Anthropic API、従量課金)と同じ ChatBackend インターフェースなので、Judge 側は差し替えるだけ。

仕組み:system プロンプトを `--system-prompt` で丸ごと置き換え、user プロンプトを標準入力で渡し、
`--output-format json` の `result` を応答本文として返す。ツールは `--tools ""` で全部外す(判定は
テキストだけでよく、ツール定義のぶん入力トークンが 10 倍以上減る)。

注意(実測、2026-09-05):
- cwd の祖先にある CLAUDE.md は自動で読み込まれ、Judge の文脈に混ざる。`--bare` は API キー必須で
  サブスクリプションでは使えない。そのため **cwd はプロジェクト外**(既定 "/")にする。
  `--no-session-persistence` を付けるので、そこにファイルは作らない。
- temperature は CLI から指定できない(引数は無視する)。同じ問い合わせは CachedBackend が返す。
- 1 回あたり Opus 5 で約 1.7 秒、推定 $0.01 相当(client 側の見積もり。サブスクリプションの使用量として消費)。
- Claude Code の中から呼ぶ(入れ子)ときは環境変数 CLAUDECODE / CLAUDE_CODE_ENTRYPOINT を外す。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess

DEFAULT_MODEL = "claude-opus-5"
NESTING_ENV_VARS = ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT")


class ClaudeCodeBackend:
    def __init__(
        self,
        model: str | None = None,
        effort: str = "medium",
        timeout: float = 180.0,
        cwd: str = "/",
    ) -> None:
        self.model = model or DEFAULT_MODEL
        self.name = f"claude-code/{self.model}"
        self.effort = effort
        self.timeout = timeout
        self.cwd = cwd
        self.calls = 0
        self.cost_usd = 0.0  # Claude Code が返す client 側の見積もりの累計

    @staticmethod
    def available() -> bool:
        return shutil.which("claude") is not None

    def command(self, system: str) -> list[str]:
        return [
            "claude",
            "-p",
            "--system-prompt",
            system,
            "--output-format",
            "json",
            "--tools",
            "",
            "--permission-mode",
            "dontAsk",
            "--max-turns",
            "1",
            "--no-session-persistence",
            "--disable-slash-commands",
            "--effort",
            self.effort,
            "--model",
            self.model,
        ]

    def complete(self, system: str, user: str, temperature: float = 0.0) -> str:
        env = {k: v for k, v in os.environ.items() if k not in NESTING_ENV_VARS}
        try:
            proc = subprocess.run(
                self.command(system),
                input=user,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                cwd=self.cwd,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(f"claude -p が {self.timeout:.0f} 秒で応答しない") from e
        if proc.returncode != 0:
            raise RuntimeError(
                f"claude -p の終了コード {proc.returncode}: {(proc.stderr or proc.stdout)[:500]}"
            )
        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"claude -p の出力が JSON でない: {proc.stdout[:500]!r}") from e
        if data.get("is_error"):
            raise RuntimeError(f"claude -p のエラー: {data.get('result')}")
        self.calls += 1
        self.cost_usd += float(data.get("total_cost_usd") or 0.0)
        return str(data.get("result", ""))
