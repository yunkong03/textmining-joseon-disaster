"""Candidate pool: every Sejong article inside each disaster episode's observation window.

Window = from the lunar month of the episode's first KMA article to the month of its last one,
including any leap month in between, plus EXTRA_MONTHS_AFTER following months.
One row per (episode, article); an article can sit in two overlapping episodes.
Rule columns come from scripts/rules.py and only decide reading order; they are not labels.

Usage: python3 10_episode_pool.py
Input:  out/episodes.csv, out/episode_articles.csv, out/corpus/sillok_kda_clean.csv.gz
Output: out/sejong_pool.csv
"""
from pathlib import Path

import pandas as pd

from rules import has_link, response_hits
from sillok_ids import parse_id

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
KING = "세종"
EXTRA_MONTHS_AFTER = 1


def month_key(row: pd.Series) -> tuple[int, int, int]:
    return (int(row["reign"]), int(row["month"]), int(bool(row["leap"])))


def episode_window(kma_ids: list[str], months: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    keys = [(s.reign, s.month, int(s.leap)) for s in map(parse_id, kma_ids)]
    lo, hi = months.index(min(keys)), months.index(max(keys))
    return months[lo: min(hi + 1 + EXTRA_MONTHS_AFTER, len(months))]


def build_pool(episodes: pd.DataFrame, ep_articles: pd.DataFrame, corpus: pd.DataFrame) -> pd.DataFrame:
    corpus = corpus.assign(mkey=corpus.apply(month_key, axis=1))
    months = sorted(corpus["mkey"].unique())
    by_month = {k: g for k, g in corpus.groupby("mkey")}
    rows = []
    for ep in episodes.itertuples():
        kma_ids = ep_articles.loc[ep_articles["episode_id"] == ep.episode_id, "article_id"].tolist()
        missing = [a for a in kma_ids if a not in corpus.index]
        if missing:
            print(f"  {ep.episode_id}: {len(missing)} KMA ids not in corpus, e.g. {missing[:2]}")
        kma_ids = [a for a in kma_ids if a in corpus.index]
        if not kma_ids:
            continue
        for mk in episode_window(kma_ids, months):
            part = by_month.get(mk)
            if part is None:
                continue
            rows.append(part.assign(episode_id=ep.episode_id, type=ep.type, subtype=ep.subtype,
                                    in_kma_episode=part.index.isin(kma_ids)))
    pool = pd.concat(rows).reset_index()
    text = pool["title"] + " " + pool["body"]
    pool["rule_resp"] = [";".join(response_hits(t)) for t in text]
    pool["rule_link"] = [has_link(t, ty) for t, ty in zip(text, pool["type"])]
    pool["rule_hit"] = (pool["rule_resp"] != "") & pool["rule_link"]
    cols = ["episode_id", "type", "subtype", "article_id", "reign", "leap", "month", "day", "seq", "title",
            "in_kma_episode", "rule_resp", "rule_link", "rule_hit"]
    return pool[cols].sort_values(["episode_id", "reign", "month", "leap", "day", "seq"])


def main() -> None:
    episodes = pd.read_csv(OUT / "episodes.csv")
    episodes = episodes[episodes["king"] == KING]
    ep_articles = pd.read_csv(OUT / "episode_articles.csv", usecols=["episode_id", "article_id"])
    corpus = pd.read_csv(OUT / "corpus" / "sillok_kda_clean.csv.gz").fillna({"title": "", "body": ""})
    pool = build_pool(episodes, ep_articles, corpus.set_index("article_id"))
    pool.to_csv(OUT / "sejong_pool.csv", index=False, encoding="utf-8-sig")
    print(f"pool rows {len(pool)} | unique articles {pool.article_id.nunique()} | episodes {pool.episode_id.nunique()}")
    print(pool.groupby("type").agg(rows=("article_id", "size"), articles=("article_id", "nunique"),
                                   kma=("in_kma_episode", "sum"), rule_hit=("rule_hit", "sum")).to_string())


if __name__ == "__main__":
    main()
