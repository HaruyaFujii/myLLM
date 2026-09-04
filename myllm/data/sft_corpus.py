"""Phase 8(Instruction Tuning)用の公開 SFT データセットを取得し、統一形式に変換する。

`SFTSpec` で 1 データセットの取得条件を指定し、`SPECS` にまとめる。各 spec について
`datasets.load_dataset(..., streaming=True)` で先頭から会話を読み進め、
`target_count` 件に達するか、データセットを読み終えたら打ち切る(GPU 学習と同居する
マシンでの実行を想定し、重い並列処理はしない。ダウンロードと軽い変換のみ)。

会話は 1 行 1 会話の JSONL として `<slug>.jsonl` に書き出す。フォーマットは::

    {"id": "smoltalk-000123", "source": "smoltalk", "lang": "en",
     "messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}

データセットごとに元のフィールド形式が異なるため、`_BUILDERS` で slug ごとの変換関数を
切り替える:

  - en_smoltalk:`messages` フィールド(role/content)をそのまま使う。
  - en_oasst2:ツリー形式(message_id / parent_id / role / lang / text)。streaming で
    全メッセージを読み、message_id をキーに親子関係を組み立ててから、lang == "en" の
    ルートについてルート→葉を 1 本にたどる(各ノードで rank 0 の子、無ければ最初に
    出現した子を選ぶ)。ツリー再構築に全件の読み込みが必要になるため、他の spec と違い
    target_count は「出力する会話数の上限」であって「読み込む行数」ではない。
  - ja_oasst2:`conversations` フィールドが既に role/content の会話になっている。
  - ja_dolly:`instruction`(+ `input`)→ user、`output` → assistant に変換する。

呼び出し側は **`import datasets` より前に**
`from myllm.utils.paths import configure_caches; configure_caches()` を呼ぶこと。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import datasets

_MAX_RETRIES = 3
_HASH_CHUNK_SIZE = 1 << 20  # 1 MiB ずつ読んで sha256 を計算する
_MIN_TOTAL_CHARS = 20
_MAX_TOTAL_CHARS = 6_000
_ALLOWED_ROLES = {"system", "user", "assistant"}
_OASST2_ROLE_MAP = {"prompter": "user", "assistant": "assistant"}


@dataclass(frozen=True)
class SFTSpec:
    """Hugging Face Hub 上の 1 SFT データセットから取得する条件。"""

    slug: str  # ファイル名・manifest のキー。例 "en_smoltalk"
    lang: str  # "en" | "ja"
    hf_path: str  # datasets.load_dataset に渡すリポジトリ ID
    hf_name: str | None  # config 名(サブセット)。無ければ None
    split: str  # "train" など
    target_count: int  # 取得する会話数の目標(全件取得したい場合は十分大きな値を指定する)
    license: str
    url: str  # データセットの Hub URL


SPECS: list[SFTSpec] = [
    SFTSpec(
        slug="en_smoltalk",
        lang="en",
        hf_path="HuggingFaceTB/smoltalk",
        hf_name="all",
        split="train",
        target_count=50_000,
        license="Apache-2.0",
        url="https://huggingface.co/datasets/HuggingFaceTB/smoltalk",
    ),
    SFTSpec(
        slug="en_oasst2",
        lang="en",
        hf_path="OpenAssistant/oasst2",
        hf_name=None,
        split="train",
        target_count=10_000,
        license="Apache-2.0",
        url="https://huggingface.co/datasets/OpenAssistant/oasst2",
    ),
    SFTSpec(
        slug="ja_oasst2",
        lang="ja",
        hf_path="llm-jp/oasst2-33k-ja",
        hf_name=None,
        split="train",
        target_count=1_000_000,  # 全件取得したいので十分大きな値にする(実件数は約 33k)
        license="Apache-2.0",
        url="https://huggingface.co/datasets/llm-jp/oasst2-33k-ja",
    ),
    SFTSpec(
        slug="ja_dolly",
        lang="ja",
        hf_path="kunishou/databricks-dolly-15k-ja",
        hf_name=None,
        split="train",
        target_count=1_000_000,  # 全件取得したいので十分大きな値にする(実件数は約 15k)
        license="CC-BY-SA-3.0",
        url="https://huggingface.co/datasets/kunishou/databricks-dolly-15k-ja",
    ),
]


def is_valid_conversation(messages: list[dict[str, str]]) -> bool:
    """統一形式の検証規則を満たすかどうかを判定する。

    規則:role は system/user/assistant のみ・system は先頭にのみ許可・
    system を除いた残りは user から始まり assistant で終わる交互列・
    すべての content は空でない文字列・全 content の合計文字数が
    [_MIN_TOTAL_CHARS, _MAX_TOTAL_CHARS] の範囲内。
    """
    if not messages:
        return False

    total_chars = 0
    for i, msg in enumerate(messages):
        role = msg.get("role")
        content = msg.get("content")
        if role not in _ALLOWED_ROLES:
            return False
        if role == "system" and i != 0:
            return False
        if not isinstance(content, str) or content.strip() == "":
            return False
        total_chars += len(content)

    body = messages[1:] if messages[0]["role"] == "system" else messages
    if not body or body[0]["role"] != "user" or body[-1]["role"] != "assistant":
        return False

    expected = "user"
    for msg in body:
        if msg["role"] != expected:
            return False
        expected = "assistant" if expected == "user" else "user"

    return _MIN_TOTAL_CHARS <= total_chars <= _MAX_TOTAL_CHARS


def _source_name(slug: str) -> str:
    """slug から言語プレフィックス("en_"/"ja_")を除いたデータセット名を取り出す。"""
    return slug.split("_", 1)[1] if "_" in slug else slug


def _transform_smoltalk(example: dict[str, Any]) -> list[dict[str, str]] | None:
    """smoltalk の 1 行(`messages` フィールド)を統一形式の messages に変換する。"""
    raw_messages = example.get("messages")
    if not raw_messages:
        return None
    messages: list[dict[str, str]] = []
    for m in raw_messages:
        role, content = m.get("role"), m.get("content")
        if role not in _ALLOWED_ROLES or not isinstance(content, str):
            return None
        messages.append({"role": role, "content": content})
    return messages


def _transform_oasst2_ja(example: dict[str, Any]) -> list[dict[str, str]] | None:
    """llm-jp/oasst2-33k-ja の 1 行(`conversations` フィールド)を統一形式に変換する。"""
    raw_messages = example.get("conversations")
    if not raw_messages:
        return None
    messages: list[dict[str, str]] = []
    for m in raw_messages:
        role, content = m.get("role"), m.get("content")
        if not isinstance(role, str) or not isinstance(content, str):
            return None
        messages.append({"role": role, "content": content})
    return messages


def _transform_dolly_ja(example: dict[str, Any]) -> list[dict[str, str]] | None:
    """dolly-15k-ja の 1 行(instruction/input/output)を統一形式に変換する。"""
    instruction, input_, output = (
        example.get("instruction"),
        example.get("input"),
        example.get("output"),
    )
    if not isinstance(instruction, str) or not isinstance(output, str):
        return None
    user_content = f"{instruction}\n{input_}" if input_ else instruction
    return [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": output},
    ]


def _load_streaming(spec: SFTSpec) -> datasets.IterableDataset:
    """spec のデータセットを streaming で読み込む。"""
    return datasets.load_dataset(spec.hf_path, name=spec.hf_name, split=spec.split, streaming=True)


def _fetch_simple(
    spec: SFTSpec,
    transform: Callable[[dict[str, Any]], list[dict[str, str]] | None],
    jsonl_path: Path,
) -> tuple[int, int]:
    """1 行 = 1 会話のデータセットを streaming で読み、target_count 件まで jsonl に書く。"""
    source = _source_name(spec.slug)
    ds = _load_streaming(spec)
    n_conv = 0
    n_chars = 0
    with jsonl_path.open("w", encoding="utf-8") as f:
        for example in ds:
            if n_conv >= spec.target_count:
                break
            messages = transform(example)
            if messages is None or not is_valid_conversation(messages):
                continue
            record = {
                "id": f"{source}-{n_conv:06d}",
                "source": source,
                "lang": spec.lang,
                "messages": messages,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            n_conv += 1
            n_chars += sum(len(m["content"]) for m in messages)
    return n_conv, n_chars


def _select_oasst2_child(child_ids: list[str], nodes: dict[str, dict[str, Any]]) -> str | None:
    """oasst2 のツリーで、次にたどる子ノードを選ぶ(rank 0、無ければ最初の子)。"""
    if not child_ids:
        return None
    for cid in child_ids:
        if nodes[cid].get("rank") == 0:
            return cid
    return child_ids[0]


def _walk_oasst2_thread(
    root_id: str, nodes: dict[str, dict[str, Any]], children: dict[str | None, list[str]]
) -> list[dict[str, str]]:
    """oasst2 のツリーをルートから葉までたどり、1 本の会話(messages)に組み立てる。"""
    messages: list[dict[str, str]] = []
    current_id: str | None = root_id
    while current_id is not None:
        node = nodes[current_id]
        role = _OASST2_ROLE_MAP.get(node.get("role"))
        text = node.get("text")
        if role is None or not isinstance(text, str):
            break
        messages.append({"role": role, "content": text})
        current_id = _select_oasst2_child(children.get(current_id, []), nodes)
    return messages


def _fetch_oasst2_en(spec: SFTSpec, jsonl_path: Path) -> tuple[int, int]:
    """oasst2 のツリーを streaming で全件読み、lang == "en" のスレッドを会話に組み立てる。

    親子関係はメッセージ全体を読まないと再構築できないため、他の spec と異なり
    データセット全体(oasst2 は数十万行程度で軽量)を読み切ってから変換する。
    出力する会話数は target_count 件までに制限する。
    """
    source = _source_name(spec.slug)
    ds = _load_streaming(spec)

    nodes: dict[str, dict[str, Any]] = {}
    children: dict[str | None, list[str]] = {}
    for example in ds:
        message_id = example.get("message_id")
        if not message_id:
            continue
        nodes[message_id] = example
        children.setdefault(example.get("parent_id"), []).append(message_id)

    n_conv = 0
    n_chars = 0
    with jsonl_path.open("w", encoding="utf-8") as f:
        for root_id in children.get(None, []):
            if n_conv >= spec.target_count:
                break
            if nodes[root_id].get("lang") != "en":
                continue
            messages = _walk_oasst2_thread(root_id, nodes, children)
            if not is_valid_conversation(messages):
                continue
            record = {
                "id": f"{source}-{n_conv:06d}",
                "source": source,
                "lang": spec.lang,
                "messages": messages,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            n_conv += 1
            n_chars += sum(len(m["content"]) for m in messages)
    return n_conv, n_chars


_BUILDERS: dict[str, Callable[[SFTSpec, Path], tuple[int, int]]] = {
    "en_smoltalk": lambda spec, path: _fetch_simple(spec, _transform_smoltalk, path),
    "en_oasst2": _fetch_oasst2_en,
    "ja_oasst2": lambda spec, path: _fetch_simple(spec, _transform_oasst2_ja, path),
    "ja_dolly": lambda spec, path: _fetch_simple(spec, _transform_dolly_ja, path),
}


def _fetch_with_retries(spec: SFTSpec, jsonl_path: Path) -> tuple[int, int]:
    """spec に対応する builder を最大 _MAX_RETRIES 回まで再試行しながら実行する。"""
    builder = _BUILDERS[spec.slug]
    last_error: Exception | None = None
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            return builder(spec, jsonl_path)
        except Exception as exc:  # noqa: BLE001 — ネットワーク由来の様々な例外をまとめて再試行する
            last_error = exc
            print(f"[retry {attempt}/{_MAX_RETRIES}] {spec.slug} の取得中にエラー: {exc}")

    raise RuntimeError(
        f"{spec.slug}({spec.hf_path}, name={spec.hf_name}) の取得に "
        f"{_MAX_RETRIES} 回失敗しました。詳細: {last_error}"
    ) from last_error


def _sha256(path: Path) -> str:
    """ファイルの sha256 を、全体をメモリに載せずに計算する。"""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(_HASH_CHUNK_SIZE), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _build_record(
    spec: SFTSpec, jsonl_path: Path, n_conversations: int, n_chars: int
) -> dict[str, Any]:
    """manifest.json 用の 1 レコードを組み立てる。"""
    return asdict(spec) | {
        "fetched_at": datetime.now(UTC).isoformat(),
        "n_conversations": n_conversations,
        "n_chars": n_chars,
        "sha256": _sha256(jsonl_path),
    }


def download_all(dest: Path, force: bool = False) -> list[dict]:
    """SPECS を取得して dest/<slug>.jsonl に保存し、dest/manifest.json を書く。

    既に dest/<slug>.jsonl と manifest 内の該当レコードが両方存在し、force=False であれば
    ダウンロードをスキップしてそのレコードを再利用する。取得に失敗した spec はスキップし、
    manifest には含めない(戻り値・print で報告する)。
    """
    dest.mkdir(parents=True, exist_ok=True)
    manifest_path = dest / "manifest.json"

    existing_by_slug: dict[str, dict] = {}
    if manifest_path.exists():
        try:
            existing_by_slug = {r["slug"]: r for r in json.loads(manifest_path.read_text("utf-8"))}
        except (json.JSONDecodeError, KeyError, TypeError):
            existing_by_slug = {}

    records: list[dict] = []
    for spec in SPECS:
        jsonl_path = dest / f"{spec.slug}.jsonl"
        if not force and jsonl_path.exists() and spec.slug in existing_by_slug:
            print(f"[skip] {spec.slug}(既存ファイルを使用)")
            records.append(existing_by_slug[spec.slug])
            continue

        print(
            f"[fetch] {spec.slug} <- {spec.hf_path}(name={spec.hf_name}, split={spec.split})  "
            f"目標 {spec.target_count:,} 件"
        )
        try:
            n_conversations, n_chars = _fetch_with_retries(spec, jsonl_path)
        except RuntimeError as exc:
            print(f"[skip] {spec.slug} の取得に失敗したためスキップします: {exc}")
            if jsonl_path.exists():
                jsonl_path.unlink()
            continue

        record = _build_record(spec, jsonl_path, n_conversations, n_chars)
        records.append(record)
        print(f"        n_conversations={n_conversations:,}  n_chars={n_chars:,}")

    manifest_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return records


def load_conversations(dest: Path, langs: tuple[str, ...] = ("en", "ja")) -> Iterator[dict]:
    """manifest を読み、指定言語の会話を順に yield する。"""
    manifest_path = dest / "manifest.json"
    records = json.loads(manifest_path.read_text("utf-8"))

    for record in records:
        if record["lang"] not in langs:
            continue
        jsonl_path = dest / f"{record['slug']}.jsonl"
        if not jsonl_path.exists():
            continue
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)
