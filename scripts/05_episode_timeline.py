"""Feasibility test: build a full timeline for one episode.

Collect EVERY sillok article in the episode's lunar months (+ following month), not only KMA-tagged
ones, then tag response keywords, disaster-link words and decision phrases with simple rules.
Rules are a first draft to be checked against human labels.

Usage: python3 05_episode_timeline.py kda-drought-047
Output: out/timeline_<episode_id>.csv, raw/sillok/articles/<id>.txt
"""
import html
import re
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

from sillok_ids import TEN_DAY_CHUNKS, month_order, month_page_ids, month_prefix, parse_id

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
ART_DIR = ROOT / "raw" / "sillok" / "articles"
BASE = "https://sillok.history.go.kr"
UA = "Mozilla/5.0"
DELAY_SEC = 0.7
EXTRA_MONTHS_AFTER = 1

RESPONSE_RULES = {
    "의례(기우·제사)": ["기우", "비를 빌", "우사", "기청", "산천에 제사", "해괴제", "석척", "토룡"],
    "근신(감선·철악·피전)": ["감선", "철악", "피전", "정전을 피", "반찬을 줄", "음악을 정지", "선(膳)을 감"],
    "구언": ["구언", "바른 말을 구", "직언"],
    "형벌완화(사면·소결)": ["사면", "소결", "죄수를 놓", "석방", "원통한", "체수(滯囚)", "옥수(獄囚)"],
    "민생(진휼·감세)": ["진휼", "구휼", "진제", "조세를 면", "감면", "견감", "곡식을 주", "환상(還上)"],
    "금령(금주 등)": ["금주", "술을 금", "도살을 금"],
    "행정(조사·파견)": ["경차관", "답험", "손실(損實)", "보고하게", "살피게"],
}
DISASTER_LINK = ["가뭄", "한재", "한기", "비가 오지", "비가 내리지", "비를 기다", "재변", "재이", "천견", "한발"]
DECISION_RULES = {
    "minister_proposal": ["아뢰기를", "상소하기를", "계하기를", "청하기를", "상언하기를"],
    "king_initiated": ["전지하기를", "명하기를", "하교하기를", "임금이 말하기를", "명하였다"],
    "accepted": ["그대로 따랐다", "그대로 따르", "윤허하였다", "옳게 여겨", "의논대로"],
    "rejected": ["윤허하지 않", "따르지 않", "들어주지 않", "불윤", "허락하지 않"],
}


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read().decode("utf-8", errors="replace")


def month_ids(code: str, leap: bool, reign: int, month: int,
              chunks: tuple[int, ...] = TEN_DAY_CHUNKS) -> list[str]:
    """Article IDs of one lunar month, merged from its ten-day pages (all chunks by default)."""
    prefix = month_prefix(code, reign, month, leap)
    found: set[str] = set()
    for page_id in month_page_ids(code, reign, month, leap, chunks):
        page = fetch(f"{BASE}/search/inspectionDayList.do?id={page_id}")
        found |= {i for i in re.findall(r"k[a-z]a_\d{8}_\d{3}", page) if i.startswith(prefix)}
        time.sleep(DELAY_SEC)
    return sorted(found)


def article_text(aid: str) -> tuple[str, str]:
    cache = ART_DIR / f"{aid}.txt"
    if cache.exists():
        title, _, body = cache.read_text(encoding="utf-8").partition("\n")
        return title, body
    page = fetch(f"{BASE}/id/{aid}")
    s = re.sub(r"<script.*?</script>|<style.*?</style>", "", page, flags=re.S)
    s = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s)))
    tm = re.search(r"기사 / \d{4}년 [^/]*?\) (.*?) 신역 바로가기", s)
    body = s.split("오류신고 국역", 1)[-1].split("【", 1)[0].strip()
    title = tm.group(1).strip() if tm else ""
    cache.write_text(f"{title}\n{body}", encoding="utf-8")
    time.sleep(DELAY_SEC)
    return title, body


def tag(text: str, rules: dict) -> dict:
    return {k: int(any(w in text for w in words)) for k, words in rules.items()}


def months_for(ep_articles: pd.DataFrame) -> list[tuple[str, bool, int, int]]:
    ids = [parse_id(aid) for aid in ep_articles["article_id"]]
    keys = {(s.code, s.leap, s.reign, s.month) for s in ids}
    last = max(ids, key=month_order)
    months = sorted(keys, key=lambda k: (k[2], k[3], int(k[1])))
    for i in range(1, EXTRA_MONTHS_AFTER + 1):
        nm, ny = last.month + i, last.reign
        if nm > 12:
            nm, ny = nm - 12, last.reign + 1
        months.append((last.code, False, ny, nm))
    return months


def main() -> None:
    ep_id = sys.argv[1]
    ART_DIR.mkdir(parents=True, exist_ok=True)
    ep_arts = pd.read_csv(OUT / "episode_articles.csv")
    ep_arts = ep_arts[ep_arts["episode_id"] == ep_id]
    kma_ids = set(ep_arts["article_id"])
    rows = []
    for code, leap, reign, month in months_for(ep_arts):
        ids = month_ids(code, leap, reign, month)
        print(f"{code} {reign}년 {'윤' if leap else ''}{month}월: {len(ids)} articles", flush=True)
        time.sleep(DELAY_SEC)
        for aid in ids:
            try:
                title, body = article_text(aid)
            except Exception as exc:
                print(f"  {aid}: FAILED {type(exc).__name__}: {exc}")
                continue
            text = f"{title} {body}"
            sid = parse_id(aid)
            rows.append({"article_id": aid, "reign": sid.reign, "lunar_month": sid.month, "leap": sid.leap,
                         "lunar_day": sid.day, "in_kma_episode": aid in kma_ids, "title": title,
                         "n_chars": len(body), "disaster_link": int(any(w in text for w in DISASTER_LINK)),
                         **tag(text, RESPONSE_RULES), **tag(text, DECISION_RULES)})
    df = pd.DataFrame(rows).sort_values(["reign", "lunar_month", "lunar_day", "article_id"])
    df.to_csv(OUT / f"timeline_{ep_id}.csv", index=False, encoding="utf-8-sig")
    resp_cols = list(RESPONSE_RULES)
    linked = df[(df[resp_cols].sum(axis=1) > 0) & (df["disaster_link"] == 1)]
    print(f"\nall articles in window: {len(df)} | KMA-tagged: {df.in_kma_episode.sum()} | "
          f"response+disaster-link: {len(linked)} (of which not in KMA: {(~linked.in_kma_episode).sum()})")
    print(df[resp_cols].sum().to_string())
    print("\n=== linked response articles (first appearance order) ===")
    for _, r in linked.iterrows():
        kinds = [c for c in resp_cols if r[c]]
        dec = [c for c in DECISION_RULES if r[c]]
        print(f"{r.lunar_month:2d}/{r.lunar_day:2d} {r.article_id} KMA={'Y' if r.in_kma_episode else 'n'} {kinds} {dec} | {r.title[:50]}")


if __name__ == "__main__":
    main()
