"""Add 300 train articles to labeling/split.csv (team decision 2026-12-13). Test and the first 300 stay as they are.

The first train sample was 41% rule hits, and 86% of those were R, so more rule hits would mostly teach the
keywords. The extra sample favours articles the keyword rule cannot catch:
  link_only  disaster word, no response word
  hit        both (rule_hit)
  resp_only  response word, no disaster word
  none       neither
New rows get batch="extra" and their keyword group; old rows get batch="base".

Usage: python3 scripts/15_extend_train.py [--write]
"""
import argparse
from pathlib import Path

import pandas as pd

from sampling import GUIDELINE_EXAMPLE_IDS, one_row_per_article, with_text

ROOT = Path(__file__).resolve().parent.parent
SPLIT = ROOT / "labeling" / "split.csv"
POOL = ROOT / "out" / "sejong_pool.csv"
SEED = 20261213
QUOTAS = {  # no eligible flood or astronomy rule hits are left, so all 80 hits are droughts
    ("link_only", "가뭄"): 60, ("link_only", "수해"): 45, ("link_only", "천문이변"): 45,
    ("hit", "가뭄"): 80,
    ("resp_only", "가뭄"): 20, ("resp_only", "수해"): 10, ("resp_only", "천문이변"): 10,
    ("none", "가뭄"): 14, ("none", "수해"): 8, ("none", "천문이변"): 8,
}


def keyword_group(pool: pd.DataFrame) -> pd.Series:
    """Group per article over all episodes it sits in (disaster words differ by episode type)."""
    by_article = pool.groupby("article_id").agg(
        hit=("rule_hit", "any"), link=("rule_link", "any"), resp=("rule_resp", lambda s: s.notna().any()))

    def name(r) -> str:
        if r.hit:
            return "hit"
        if r.link:
            return "link_only"
        return "resp_only" if r.resp else "none"

    return by_article.apply(name, axis=1)


def draw(candidates: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for (group, kind), n in QUOTAS.items():
        cell = candidates[(candidates["group"] == group) & (candidates["type"] == kind)]
        if len(cell) < n:
            raise SystemExit(f"{group}/{kind}: need {n}, only {len(cell)} left")
        early = cell[cell["period"] == "early"]
        late = cell[cell["period"] == "late"]
        n_early = min(len(early), max(n // 2, n - len(late)))
        parts += [early.sample(n_early, random_state=SEED), late.sample(n - n_early, random_state=SEED)]
    return pd.concat(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="append to labeling/split.csv (otherwise dry run)")
    args = ap.parse_args()
    split = pd.read_csv(SPLIT)
    if "batch" in split.columns:
        raise SystemExit(f"{SPLIT} already has the extra batch")
    raw_pool = pd.read_csv(POOL)
    groups = keyword_group(raw_pool)
    pool = one_row_per_article(raw_pool)
    pool["group"] = pool["article_id"].map(groups)
    calib = set(pd.read_csv(ROOT / "labeling" / "calibration_12.csv")["article_id"])
    pool = pool[~pool["article_id"].isin(calib | GUIDELINE_EXAMPLE_IDS | set(split["article_id"]))]
    corpus = pd.read_csv(ROOT / "out" / "corpus" / "sillok_kda.csv.gz", usecols=["article_id", "body"])
    extra = draw(with_text(pool, corpus)).assign(split="train", batch="extra")
    base = split.assign(batch="base", group=split["article_id"].map(groups))
    out = pd.concat([base, extra[base.columns]], ignore_index=True)
    if out["article_id"].duplicated().any():
        raise SystemExit("duplicate article_id after adding the extra batch")
    print(out.groupby(["split", "batch", "group", "type"]).size().unstack("type", fill_value=0).to_string())
    if args.write:
        out.to_csv(SPLIT, index=False, encoding="utf-8-sig")
        print(f"wrote {SPLIT} ({len(out)} rows)")
    else:
        print("dry run: nothing written")


if __name__ == "__main__":
    main()
