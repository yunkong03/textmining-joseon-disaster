"""Check our data and episode definition against 이정철 (2016) <표2>, <표3> (refs/derived/).

1. Measure dates (기우제, 금주, 관형, 사시): is there a corpus article on that lunar date mentioning the measure?
   -> tests corpus completeness and keyword coverage.
   Is the date inside one of our drought episode windows? -> tests the episode definition.
2. Year level: our drought episodes per reign year vs Lee's rain-ritual type (A-D) and real drought years.

Usage: python3 11_validate_lee2016.py
Output: out/validation/lee2016_dates.csv, out/validation/lee2016_years.csv
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "refs" / "derived"
OUT = ROOT / "out" / "validation"
MEASURE_WORDS = {
    "기우제": ["기우", "비를 빌", "비 오기를 빌", "석척", "토룡", "우사", "원단", "원구", "기도"],
    "금주": ["금주", "술을 금", "술 사용", "술 쓰는", "술을 쓰지", "술마시", "술 마시"],
    "관형": ["죄수", "석방", "소결", "사면", "옥", "죄를 용서", "가벼운 죄"],
    "사시": ["시장", "저자", "사시"],
}
TYPE_RANK = {"A": 0, "B": 1, "C": 2, "D": 3}


def load_corpus() -> pd.DataFrame:
    c = pd.read_csv(ROOT / "out" / "corpus" / "sillok_kda_clean.csv.gz").fillna({"title": "", "body": ""})
    c["text"] = c["title"] + " " + c["body"]
    return c


def check_dates(table: pd.DataFrame, corpus: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame:
    by_day = {k: g for k, g in corpus.groupby(["reign", "leap", "month", "day"])}
    drought_days = set(map(tuple, pool[pool["type"] == "가뭄"][["reign", "leap", "month", "day"]].values))
    drought_months = {(r, lp, m) for r, lp, m, _ in drought_days}
    rows = []
    for t in table[table["measure"].isin(MEASURE_WORDS)].itertuples():
        day = by_day.get((t.reign, t.leap, t.month, t.day))
        words = MEASURE_WORDS[t.measure]
        found = day is not None and day["text"].map(lambda s: any(w in s for w in words)).any()
        rows.append({"reign": t.reign, "measure": t.measure, "leap": t.leap, "month": t.month, "day": t.day,
                     "articles_that_day": 0 if day is None else len(day), "measure_found": found,
                     "in_drought_window": (t.reign, t.leap, t.month) in drought_months})
    return pd.DataFrame(rows)


def check_years(years: pd.DataFrame, episodes: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame:
    ep = episodes[(episodes["king"] == "세종") & (episodes["type"] == "가뭄")].copy()
    ep["reign"] = ep["first_article"].str[5:7].astype(int)
    ours = ep.groupby("reign").agg(episodes=("episode_id", "size"), kma_articles=("n_articles", "sum"))
    hits = pool[(pool["type"] == "가뭄") & pool["rule_hit"]].groupby("reign")["article_id"].nunique().rename("rule_hit_articles")
    out = years.set_index("reign").join(ours).join(hits).fillna(0)
    out["type_rank"] = out["raingod_type"].map(TYPE_RANK)
    return out.reset_index()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    corpus = load_corpus()
    pool = pd.read_csv(ROOT / "out" / "sejong_pool.csv")
    episodes = pd.read_csv(ROOT / "out" / "episodes.csv")
    dates = check_dates(pd.read_csv(REF / "lee2016_table2.csv"), corpus, pool)
    dates.to_csv(OUT / "lee2016_dates.csv", index=False, encoding="utf-8-sig")
    print("=== 1. measure dates from Lee <표2> ===")
    print(dates.groupby("measure").agg(dates=("day", "size"), corpus_has_day=("articles_that_day", lambda s: (s > 0).mean()),
                                       measure_found=("measure_found", "mean"),
                                       in_drought_window=("in_drought_window", "mean")).round(2).to_string())
    years = check_years(pd.read_csv(REF / "lee2016_drought_years.csv"), episodes, pool)
    years.to_csv(OUT / "lee2016_years.csv", index=False, encoding="utf-8-sig")
    print("\n=== 2. year level: Lee type vs our drought episodes ===")
    print(years.groupby("raingod_type")[["kma_articles", "rule_hit_articles"]].mean().round(1).to_string())
    print(f"spearman(type_rank, kma_articles) = {years['type_rank'].corr(years['kma_articles'], method='spearman'):.2f}")
    top5 = set(years.nlargest(5, "kma_articles")["reign"])
    real = set(years.loc[years["real_drought"], "reign"])
    print(f"our top-5 years by KMA drought articles: {sorted(top5)} | Lee real drought years: {sorted(real)} | overlap {len(top5 & real)}/5")


if __name__ == "__main__":
    main()
