"""Group KMA disaster articles into episodes and count episodes per (king, disaster type) stratum.

Gap rules are starting points to be validated, not historical facts:
  drought: same king, records <= GAP_DAYS["drought"] apart -> same episode
  flood:   14-day gap (7 and 30 as sensitivity)
  eclipse: each eclipse date is its own episode
  comet:   30-day gap (continuous observation of one object)
Outputs: out/episodes.csv, out/episode_articles.csv, out/strata_counts.csv
"""
import datetime as dt
import json
from functools import cache
from pathlib import Path

import pandas as pd

from sillok_ids import make_id

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "raw" / "kma" / "kma_articles_with_category.csv"
OUT = ROOT / "out"
KINGS = ["태종", "세종", "세조", "성종"]
KING_CODE = {"태종": "kca", "세종": "kda", "세조": "kga", "성종": "kia"}
SUBTYPE_RULES = {  # subtype -> KMA category labels
    "drought": ["기후>가뭄", "재해>한재"],
    "flood": ["재해>수재"],
    "eclipse": ["천문>일식"],
    "comet": ["천문>혜성"],
}
TYPE_OF = {"drought": "가뭄", "flood": "수해", "eclipse": "천문이변", "comet": "천문이변"}
GAP_DAYS = {"drought": 30, "flood": 14, "eclipse": 0, "comet": 30}
SENSITIVITY = {"drought": [15, 30, 60], "flood": [7, 14, 30], "eclipse": [0], "comet": [15, 30, 60]}


@cache
def leap_month_by_reign(code: str) -> dict[int, int]:
    """Reign year -> its leap month, read from the crawled month index (08_crawl_reign.py).

    KMA writes leap months as '윤0', '윤1', '윤2' without a reliable month number, but a reign year
    has at most one leap month, so the crawled index tells which month it was.
    """
    path = ROOT / "raw" / "sillok" / "month_index" / f"{code}.json"
    if not path.exists():
        return {}
    index = json.loads(path.read_text(encoding="utf-8"))
    return {int(k[1:3]): int(k[3:5]) for k, v in index.items() if k.startswith("2") and v}


def article_id(row: pd.Series) -> str:
    code = KING_CODE[row["king"]]
    lm = str(row["lunar_month"])
    leap = "윤" in lm
    month = int("".join(ch for ch in lm if ch.isdigit()) or 0)
    reign = int(row["reign"])
    if leap:
        month = leap_month_by_reign(code).get(reign, month)
    return make_id(code, reign, month, leap, int(row["lunar_day"]), int(row["seq"]))


def safe_date(y: int, m: int, d: int) -> dt.date | None:
    try:
        return dt.date(int(y), int(m), int(d))
    except (ValueError, TypeError):
        return None


def load() -> pd.DataFrame:
    a = pd.read_csv(SRC)
    a = a[a["king"].isin(KINGS)].copy()
    a["cat"] = a["cat"].fillna("")
    a["date"] = [safe_date(y, m, d) for y, m, d in zip(a.year, a.month, a.day)]
    a["reign"] = pd.to_numeric(a["reign"].replace("즉위", 0), errors="coerce")
    a = a.dropna(subset=["reign", "seq"])
    bad = a["date"].isna().sum()
    if bad:
        print(f"WARNING: {bad} rows with invalid Gregorian date dropped")
    a = a.dropna(subset=["date"])
    a["ord"] = a["date"].map(lambda d: d.toordinal())
    a["article_id"] = a.apply(article_id, axis=1)
    rows = []
    for sub, cats in SUBTYPE_RULES.items():
        hit = a[a["cat"].apply(lambda s: any(c in s.split("|") for c in cats))]
        rows.append(hit.assign(subtype=sub))
    return pd.concat(rows, ignore_index=True)


def assign_episodes(df: pd.DataFrame, gaps: dict) -> pd.DataFrame:
    out = []
    for (king, sub), g in df.sort_values("ord").groupby(["king", "subtype"]):
        g = g.drop_duplicates("article_id").sort_values("ord").copy()
        new_ep = g["ord"].diff().fillna(10**6) > gaps[sub]
        g["ep_seq"] = new_ep.cumsum()
        g["episode_id"] = [f"{KING_CODE[king]}-{sub}-{n:03d}" for n in g["ep_seq"]]
        out.append(g)
    return pd.concat(out, ignore_index=True)


def summarize(arts: pd.DataFrame) -> pd.DataFrame:
    ep = arts.groupby("episode_id").agg(
        king=("king", "first"), subtype=("subtype", "first"),
        start=("date", "min"), end=("date", "max"), ord0=("ord", "min"), ord1=("ord", "max"), n_articles=("article_id", "nunique"),
        first_article=("article_id", "first"), last_article=("article_id", "last"))
    ep["type"] = ep["subtype"].map(TYPE_OF)
    ep["span_days"] = ep["ord1"] - ep["ord0"] + 1
    return ep.reset_index()


def main() -> None:
    df = load()
    arts = assign_episodes(df, GAP_DAYS)
    ep = summarize(arts)
    arts.to_csv(OUT / "episode_articles.csv", index=False, encoding="utf-8-sig")
    ep.to_csv(OUT / "episodes.csv", index=False, encoding="utf-8-sig")

    strata = ep.pivot_table(index="king", columns="type", values="episode_id", aggfunc="count").reindex(KINGS).fillna(0).astype(int)
    multi = ep[ep.n_articles >= 3].pivot_table(index="king", columns="type", values="episode_id", aggfunc="count").reindex(KINGS).fillna(0).astype(int)
    strata.to_csv(OUT / "strata_counts.csv", encoding="utf-8-sig")
    print("=== episodes per stratum (default gaps) ===")
    print(strata.to_string())
    print("\n=== episodes with >=3 articles (timeline-worthy) ===")
    print(multi.to_string())

    print("\n=== sensitivity: episode count by gap ===")
    for sub, gaps in SENSITIVITY.items():
        for gap in gaps:
            e = summarize(assign_episodes(df[df.subtype == sub], {**GAP_DAYS, sub: gap}))
            counts = e.groupby("king").size().reindex(KINGS).fillna(0).astype(int).to_dict()
            print(f"  {sub:8s} gap={gap:3d}: {counts}")

    print("\n=== largest episodes ===")
    print(ep.sort_values("n_articles", ascending=False).head(12)[
        ["episode_id", "king", "subtype", "start", "end", "span_days", "n_articles"]].to_string(index=False))


if __name__ == "__main__":
    main()
