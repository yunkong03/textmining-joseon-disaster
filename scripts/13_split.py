"""Draw the labeled sample and fix the train/test split.

Sample = TEST_N + TRAIN_N unique Sejong articles from the candidate pool, stratified by
disaster type x period (before/after 1436) x rule hit, so rare cells still appear in the test set.
Rule-hit articles are over-sampled (RULE_HIT_SHARE) because most pool articles are unrelated;
the rest are random non-hit articles so we can measure what the rules miss (guideline section 7).
Calibration items and guideline examples are excluded.

Default is a dry run that only prints counts. Write the file only after the team agrees on the numbers:
    python3 13_split.py --write
Output: labeling/split.csv (article_id, split, episode_id, type, period, rule_hit)
"""
import argparse
from pathlib import Path

import pandas as pd

from sampling import GUIDELINE_EXAMPLE_IDS, one_row_per_article, with_text

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261205
TEST_N, TRAIN_N = 100, 300
TYPE_SHARE = {"가뭄": 0.5, "수해": 0.25, "천문이변": 0.25}
RULE_HIT_SHARE = 0.6
OUT = ROOT / "labeling" / "split.csv"


def quotas(total: int) -> dict[tuple[str, bool], int]:
    q = {}
    for ty, share in TYPE_SHARE.items():
        n = round(total * share)
        q[(ty, True)] = round(n * RULE_HIT_SHARE)
        q[(ty, False)] = n - q[(ty, True)]
    return q


def draw(pool: pd.DataFrame, total: int, seed: int) -> pd.DataFrame:
    parts = []
    for (ty, hit), n in quotas(total).items():
        cell = pool[(pool["type"] == ty) & (pool["rule_hit"] == hit)]
        if len(cell) < n:
            print(f"  WARNING {ty} rule_hit={hit}: need {n}, only {len(cell)}")
        # split n evenly across periods, then fill from the other period if one is short
        by_period = [cell[cell["period"] == p] for p in ("early", "late")]
        half = [n // 2, n - n // 2]
        taken = [g.sample(min(k, len(g)), random_state=seed) for g, k in zip(by_period, half)]
        short = n - sum(len(t) for t in taken)
        if short > 0:
            rest = cell.drop(pd.concat(taken).index)
            taken.append(rest.sample(min(short, len(rest)), random_state=seed))
        parts.extend(taken)
    drawn = pd.concat(parts)
    return top_up(pool, drawn, total, seed)


def top_up(pool: pd.DataFrame, drawn: pd.DataFrame, total: int, seed: int) -> pd.DataFrame:
    """Fill cells that ran short: first from the same disaster type, then from anything left."""
    for ty, share in TYPE_SHARE.items():
        missing = round(total * share) - (drawn["type"] == ty).sum()
        rest = pool[(pool["type"] == ty) & ~pool.index.isin(drawn.index)]
        if missing > 0 and len(rest):
            drawn = pd.concat([drawn, rest.sample(min(missing, len(rest)), random_state=seed)])
    missing = total - len(drawn)
    if missing > 0:
        rest = pool[~pool.index.isin(drawn.index)]
        drawn = pd.concat([drawn, rest.sample(min(missing, len(rest)), random_state=seed)])
    return drawn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write labeling/split.csv (otherwise dry run)")
    args = ap.parse_args()
    if args.write and OUT.exists():
        raise SystemExit(f"{OUT} already exists; the test split is fixed once written. Delete it on purpose to redraw.")
    calib = set(pd.read_csv(ROOT / "labeling" / "calibration_12.csv")["article_id"])
    pool = one_row_per_article(pd.read_csv(ROOT / "out" / "sejong_pool.csv"))
    pool = pool[~pool["article_id"].isin(calib | GUIDELINE_EXAMPLE_IDS)]
    corpus = pd.read_csv(ROOT / "out" / "corpus" / "sillok_kda.csv.gz", usecols=["article_id", "body"])
    pool = with_text(pool, corpus).drop(columns="body")  # 60~1800 chars: readable in one sitting
    test = draw(pool, TEST_N, SEED).assign(split="test")
    train = draw(pool.drop(test.index), TRAIN_N, SEED + 1).assign(split="train")
    split = pd.concat([test, train])[["article_id", "split", "episode_id", "type", "period", "rule_hit"]]
    print(split.groupby(["split", "type", "period", "rule_hit"]).size().unstack(["rule_hit"]).fillna(0).astype(int).to_string())
    print(f"total {len(split)} (test {len(test)}, train {len(train)})")
    if args.write:
        split.to_csv(OUT, index=False, encoding="utf-8-sig")
        print(f"wrote {OUT}")
    else:
        print("dry run: nothing written (use --write after the team agrees)")


if __name__ == "__main__":
    main()
