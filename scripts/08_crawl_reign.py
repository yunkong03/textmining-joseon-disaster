"""Crawl every sillok article of one king (Korean translation), resumable.

Walks every lunar month (normal and leap) of each reign year, lists article IDs,
downloads each article into the shared cache (raw/sillok/articles/<id>.txt),
then exports one corpus file for sharing.

Usage:
  python3 08_crawl_reign.py kda 0 32          # 세종: 즉위년(0) ~ 32년
  python3 08_crawl_reign.py kda 0 32 --export-only
Output:
  raw/sillok/month_index/<code>.json   month -> article IDs (resume cache)
  out/corpus/sillok_<code>.csv.gz      article_id, reign, leap, month, day, seq, title, body
"""
import gzip
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

from sillok_ids import parse_id

ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = ROOT / "raw" / "sillok" / "month_index"
CORPUS_DIR = ROOT / "out" / "corpus"
MAX_RETRIES = 3
RETRY_WAIT_SEC = 10
NORMAL_PREFIX, LEAP_PREFIX = "1", "2"  # month index keys: 1RRMM normal month, 2RRMM leap month
INDEX_VERSION_KEY, INDEX_VERSION = "_version", 4
TITLE_JUNK_RE = re.compile(r"^\d+년 ")  # page header leaks a "N년 " prefix into scraped titles

_spec = importlib.util.spec_from_file_location("timeline", ROOT / "scripts" / "05_episode_timeline.py")
timeline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(timeline)


def with_retry(fn, *args):
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return fn(*args)
        except Exception as exc:  # network errors: retry, then re-raise
            if attempt == MAX_RETRIES:
                raise
            print(f"  retry {attempt} {args}: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(RETRY_WAIT_SEC * attempt)


def load_index(path: Path, v1_backup: Path) -> dict:
    """Month index cache. v1 read normal months from the six-digit page (complete) but missed leap months;
    v2 read only the first ten days of leap months. From v4 on, leap months are re-listed from ten-day pages."""
    index = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    version = index.get(INDEX_VERSION_KEY, 1)
    if version == INDEX_VERSION:
        return index
    kept = {k: v for k, v in index.items() if version == 3 and k != INDEX_VERSION_KEY}  # v3 used all chunks
    if v1_backup.exists():
        v1 = json.loads(v1_backup.read_text(encoding="utf-8"))
        kept = {**{k: v for k, v in v1.items() if k.startswith(NORMAL_PREFIX)}, **kept}
    elif version < 3:
        kept.update({k: v for k, v in index.items() if k.startswith(NORMAL_PREFIX)})
    return {INDEX_VERSION_KEY: INDEX_VERSION, **kept}


def list_month(code: str, leap: bool, reign: int, month: int) -> list[str]:
    """Leap months are rare: probe the first ten days and list the rest only if the month exists."""
    if leap and not with_retry(timeline.month_ids, code, leap, reign, month, (0,)):
        return []
    return with_retry(timeline.month_ids, code, leap, reign, month)


def build_index(code: str, first: int, last: int) -> dict[str, list[str]]:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    path = INDEX_DIR / f"{code}.json"
    index = load_index(path, INDEX_DIR / f"{code}_v1_backup.json")
    for reign in range(first, last + 1):
        for month in range(1, 13):
            for leap in (False, True):
                key = f"{LEAP_PREFIX if leap else NORMAL_PREFIX}{reign:02d}{month:02d}"
                if key in index:
                    continue
                index[key] = list_month(code, leap, reign, month)
                if index[key]:
                    print(f"{code} {reign}년 {'윤' if leap else ''}{month}월: {len(index[key])}", flush=True)
            path.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    return index


def crawl_articles(ids: list[str]) -> list[str]:
    timeline.ART_DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    for n, aid in enumerate(ids, 1):
        try:
            with_retry(timeline.article_text, aid)
        except Exception as exc:
            failed.append(aid)
            print(f"  {aid}: FAILED {type(exc).__name__}: {exc}", flush=True)
        if n % 500 == 0:
            print(f"articles {n}/{len(ids)} (failed {len(failed)})", flush=True)
    return failed


def export(code: str, ids: list[str]) -> Path:
    rows = []
    for aid in ids:
        cache = timeline.ART_DIR / f"{aid}.txt"
        if not cache.exists():
            continue
        title, _, body = cache.read_text(encoding="utf-8").partition("\n")
        sid = parse_id(aid)
        rows.append({"article_id": aid, "reign": sid.reign, "leap": sid.leap,
                     "month": sid.month, "day": sid.day, "seq": sid.seq,
                     "title": TITLE_JUNK_RE.sub("", title), "body": body})
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    out = CORPUS_DIR / f"sillok_{code}.csv.gz"
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        pd.DataFrame(rows).to_csv(fh, index=False)
    print(f"exported {len(rows)}/{len(ids)} articles -> {out}")
    return out


def main() -> None:
    if len(sys.argv) < 4:
        raise SystemExit("usage: 08_crawl_reign.py <code> <first_reign> <last_reign> [--export-only]")
    code, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    index = build_index(code, first, last)
    ids = sorted({i for k, v in index.items() if k != INDEX_VERSION_KEY for i in v})
    print(f"{code}: {len(ids)} article IDs", flush=True)
    if "--export-only" not in sys.argv:
        failed = crawl_articles(ids)
        print(f"crawl done, failed {len(failed)}: {failed[:20]}", flush=True)
    export(code, ids)


if __name__ == "__main__":
    main()
