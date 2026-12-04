"""Probe sillok.history.go.kr search: 국역/원문 hit counts and per-king 국역 counts for terms.

Usage: python3 03_sillok_probe.py 가뭄 구언 ...
Output: out/sillok_term_counts.csv (appends/overwrites per run), raw/sillok/probe_<term>.html
"""
import csv
import html
import http.cookiejar
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw" / "sillok"
OUT_CSV = ROOT / "out" / "sillok_term_counts.csv"
BASE = "https://sillok.history.go.kr"
KINGS = ("태종", "세종", "세조", "성종")
DELAY_SEC = 1.0


def make_opener() -> urllib.request.OpenerDirector:
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    opener.addheaders = [("User-Agent", "Mozilla/5.0"), ("Referer", f"{BASE}/main/main.do")]
    opener.open(f"{BASE}/main/main.do", timeout=60).read()
    return opener


def search_html(opener: urllib.request.OpenerDirector, term: str, page: int = 1) -> str:
    data = urllib.parse.urlencode({"id": "", "topSearchWord": term, "topSearchWord_ime": term,
                                   "pageIndex": page, "initPageUnit": 0}).encode("utf-8")
    with opener.open(f"{BASE}/search/searchResultList.do", data, timeout=60) as resp:
        return resp.read().decode("utf-8", errors="replace")


def to_text(page_html: str) -> str:
    s = re.sub(r"<script.*?</script>|<style.*?</style>", "", page_html, flags=re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s)))


def parse_counts(text: str) -> dict:
    row = {}
    m = re.search(r"국역\(([\d,]+)\)\s*원문\(([\d,]+)\)", text)
    row["kor_total"] = int(m.group(1).replace(",", "")) if m else -1
    row["hanja_total"] = int(m.group(2).replace(",", "")) if m else -1
    block = text.split("검색결과 분류", 1)[-1][:1500]
    for k in KINGS:
        km = re.search(rf"\s{k}\s\(([\d,]+)\)", block)
        row[k] = int(km.group(1).replace(",", "")) if km else 0
    return row


def main() -> None:
    opener = make_opener()
    rows = []
    for term in sys.argv[1:]:
        page = search_html(opener, term)
        (RAW / f"probe_{term}.html").write_text(page, encoding="utf-8")
        row = {"term": term, **parse_counts(to_text(page))}
        rows.append(row)
        print(row, flush=True)
        time.sleep(DELAY_SEC)
    with OUT_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
