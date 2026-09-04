"""文字レベル言語モデル用の小さな日英コーパスを取得・整形する。

対象は 4 件:
  - TinyShakespeare(en):GitHub の生テキストをそのまま取得
  - 青空文庫の日本語作品 3 件(ja):カードページから zip の URL を動的に取得し、
    ルビ・注記・ヘッダ(凡例)・フッタ(底本情報)を取り除いて本文だけに整形する

`download_all()` は取得結果を `<slug>.txt`(UTF-8)と `manifest.json` に保存し、
`load_corpus()` は manifest を読んで指定言語のテキストを連結して返す。
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

# プロジェクトルート相対のデフォルト置き場。実際の呼び出し側(scripts/phase02_data.py 等)は
# myllm.utils.paths.DATA_DIR / "raw" / "char" を dest として渡す。
CHAR_DIR = Path("data/raw/char")

_HTTP_TIMEOUT = 30.0
_USER_AGENT = "myllm-char-corpus/0.1 (educational char-level LM corpus fetcher)"

# 青空文庫のヘッダ(凡例)を囲む区切り線。ハイフンが 5 個以上続く行にマッチさせる。
_DASH_LINE_RE = re.compile(r"^-{5,}$")
# ルビ:《…》、ルビの開始位置を示す ｜、入力者注:［＃…］
_RUBY_RE = re.compile(r"《[^》]*》")
_NOTE_RE = re.compile(r"［＃[^］]*］")
# 3 連続以上の空行を 2 つ(空行 1 個)に詰める
_BLANK_RUN_RE = re.compile(r"\n{3,}")
# カード URL から著者ディレクトリ("000148" のような数字)を取り出す
_AUTHOR_DIR_RE = re.compile(r"/cards/(\d+)/")


@dataclass(frozen=True)
class CorpusSpec:
    """1 つのコーパス(1 作品)の取得元メタデータ。"""

    slug: str  # ファイル名に使う識別子。例 "en_tinyshakespeare"
    lang: str  # "en" | "ja"
    title: str
    author: str
    url: str  # 取得元(TinyShakespeare は txt 直リンク、青空文庫はカードページ URL)
    license: str


SPECS: list[CorpusSpec] = [
    CorpusSpec(
        slug="en_tinyshakespeare",
        lang="en",
        title="TinyShakespeare",
        author="William Shakespeare",
        url="https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        license="Public domain (Shakespeare)",
    ),
    CorpusSpec(
        slug="ja_wagahai_neko",
        lang="ja",
        title="吾輩は猫である",
        author="夏目漱石",
        url="https://www.aozora.gr.jp/cards/000148/card789.html",
        license="Public domain (著作権保護期間満了、青空文庫)",
    ),
    CorpusSpec(
        slug="ja_botchan",
        lang="ja",
        title="坊っちゃん",
        author="夏目漱石",
        url="https://www.aozora.gr.jp/cards/000148/card752.html",
        license="Public domain (著作権保護期間満了、青空文庫)",
    ),
    CorpusSpec(
        slug="ja_ginga_tetsudo",
        lang="ja",
        title="銀河鉄道の夜",
        author="宮沢賢治",
        url="https://www.aozora.gr.jp/cards/000081/card456.html",
        license="Public domain (著作権保護期間満了、青空文庫)",
    ),
]


def _http_get(url: str) -> bytes:
    """URL の内容をバイト列で取得する(標準ライブラリの urllib のみ使用)。"""
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=_HTTP_TIMEOUT) as response:
        return response.read()


def _normalize_newlines(text: str) -> str:
    """CRLF / CR を LF に統一する。"""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _extract_zip_filename(card_html: str) -> str:
    """青空文庫のカードページ HTML から本文 zip のファイル名を抽出する。"""
    patterns = (
        r'href="\.?/?files/(\d+_ruby_\d+\.zip)"',
        r'href="\.?/?files/(\d+_txt_\d+\.zip)"',
    )
    for pattern in patterns:
        match = re.search(pattern, card_html)
        if match is not None:
            return match.group(1)
    raise ValueError(
        f"カードページから zip ファイル名を見つけられませんでした: {card_html[:200]!r}"
    )


def _extract_author_dir(card_url: str) -> str:
    """カード URL(.../cards/000148/card789.html)から著者ディレクトリ(000148)を取り出す。"""
    match = _AUTHOR_DIR_RE.search(card_url)
    if match is None:
        raise ValueError(f"カード URL から author_dir を抽出できません: {card_url}")
    return match.group(1)


def _fetch_aozora_raw_text(card_url: str) -> str:
    """青空文庫のカードページから zip をたどって本文テキスト(未整形)を取得する。"""
    card_html = _http_get(card_url).decode("utf-8", errors="replace")
    zip_filename = _extract_zip_filename(card_html)
    author_dir = _extract_author_dir(card_url)
    zip_url = f"https://www.aozora.gr.jp/cards/{author_dir}/files/{zip_filename}"
    zip_bytes = _http_get(zip_url)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        txt_names = [name for name in zf.namelist() if name.lower().endswith(".txt")]
        if not txt_names:
            raise ValueError(f"zip 内に txt ファイルが見つかりません: {zip_url}")
        raw_bytes = zf.read(txt_names[0])
    # 青空文庫の本文ファイルは cp932(Shift_JIS 拡張)で配布されている
    return raw_bytes.decode("cp932", errors="replace")


def _format_aozora_text(raw: str) -> str:
    """青空文庫の生テキストからヘッダ・フッタ・ルビ・注記を取り除いて本文だけにする。"""
    text = _normalize_newlines(raw)
    lines = text.split("\n")

    # ヘッダ:区切り線(----------)で囲まれた「凡例」ブロックを、2 回目の区切り線まで削除。
    # 区切り線が 2 本未満(凡例なしの作品)の場合はタイトル・著者行をそのまま残す。
    dash_indices = [i for i, line in enumerate(lines) if _DASH_LINE_RE.match(line.strip())]
    if len(dash_indices) >= 2:
        lines = lines[dash_indices[1] + 1 :]

    # フッタ:「底本：」で始まる行以降をすべて削除
    footer_index = next((i for i, line in enumerate(lines) if line.startswith("底本：")), None)
    if footer_index is not None:
        lines = lines[:footer_index]

    text = "\n".join(lines)
    text = _RUBY_RE.sub("", text)  # ルビ《…》を削除
    text = text.replace("｜", "")  # ルビ開始位置の記号を削除
    text = _NOTE_RE.sub("", text)  # 入力者注［＃…］を削除

    text = text.strip("\n")
    text = _BLANK_RUN_RE.sub("\n\n", text)  # 3 連続以上の空行を 2 つに詰める
    return text


def _fetch_and_format(spec: CorpusSpec) -> str:
    """SPECS の 1 件を取得し、整形済みテキストを返す。"""
    if spec.lang == "ja":
        raw = _fetch_aozora_raw_text(spec.url)
        return _format_aozora_text(raw)
    # en:TinyShakespeare はそのまま保存(改行だけ LF に統一)
    raw_bytes = _http_get(spec.url)
    return _normalize_newlines(raw_bytes.decode("utf-8", errors="replace"))


def _build_record(spec: CorpusSpec, text: str) -> dict:
    """manifest.json 用の 1 レコードを組み立てる。"""
    encoded = text.encode("utf-8")
    return asdict(spec) | {
        "fetched_at": datetime.now(UTC).isoformat(),
        "n_chars": len(text),
        "n_bytes": len(encoded),
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def download_all(dest: Path, force: bool = False) -> list[dict]:
    """全 SPECS を取得・整形して dest/<slug>.txt(UTF-8)に保存し、dest/manifest.json を書く。

    既に dest/manifest.json に該当 slug のレコードがあり、dest/<slug>.txt も存在し、
    force=False であればダウンロードをスキップしてそのレコードを再利用する。
    戻り値は manifest のレコード一覧(SPECS と同じ順序)。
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
        txt_path = dest / f"{spec.slug}.txt"
        if not force and txt_path.exists() and spec.slug in existing_by_slug:
            print(f"[skip] {spec.slug}(既存ファイルを使用)")
            records.append(existing_by_slug[spec.slug])
            continue

        print(f"[fetch] {spec.slug} <- {spec.url}")
        text = _fetch_and_format(spec)
        txt_path.write_text(text, encoding="utf-8")
        record = _build_record(spec, text)
        records.append(record)
        print(f"        n_chars={record['n_chars']:,}  n_bytes={record['n_bytes']:,}")

    manifest_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return records


def load_corpus(dest: Path, langs: tuple[str, ...] = ("en", "ja")) -> str:
    """manifest を読み、指定言語のテキストを連結して返す(各文書の間は "\\n\\n")。"""
    manifest_path = dest / "manifest.json"
    records = json.loads(manifest_path.read_text("utf-8"))
    texts = [
        (dest / f"{record['slug']}.txt").read_text("utf-8")
        for record in records
        if record["lang"] in langs
    ]
    return "\n\n".join(texts)


def load_documents(dest: Path, langs: tuple[str, ...] = ("en", "ja")) -> list[tuple[str, str, str]]:
    """manifest を読み、指定言語の文書を (slug, lang, text) の一覧で返す。

    train / val の分割は文書ごとに行う必要がある(連結後に末尾を切ると
    特定の言語・作品だけが val になってしまう)ため、連結前の単位で返す。
    """
    manifest_path = dest / "manifest.json"
    records = json.loads(manifest_path.read_text(encoding="utf-8"))
    docs: list[tuple[str, str, str]] = []
    for rec in records:
        if rec["lang"] not in langs:
            continue
        text = (dest / f"{rec['slug']}.txt").read_text(encoding="utf-8")
        docs.append((rec["slug"], rec["lang"], text))
    return docs
