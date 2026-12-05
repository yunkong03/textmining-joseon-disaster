"""Calibration set v2: 12 Sejong articles every annotator labels before the real labeling starts.

Mix chosen to exercise the guideline, not to be representative:
  가뭄 4 (rule-hit early/late, rule-hit any, no-hit), 수해 3, 천문이변 3, edge cases 2 (사면 辭免, 졸기).
Guideline examples (A-H) are excluded. The old 4-king set is kept in labeling/archive/.

Run once: the output is fixed because labeling/calibration_key.md is written for these 12 articles.
Usage: python3 12_calibration_sejong.py [--force]
Output: labeling/calibration_12.csv
"""
import sys
from pathlib import Path

import pandas as pd

from sampling import GUIDELINE_EXAMPLE_IDS, one_row_per_article, with_text

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "labeling" / "calibration_12.csv"
SEED = 20261205
LABEL_COLS = ["article_kind", "link_basis", "resp_types", "proposer", "king_decision", "evidence", "memo"]
SLOTS = [  # (name, filter on the per-article pool)
    ("drought_hit_early", lambda d: (d.type == "가뭄") & d.rule_hit & (d.period == "early")),
    ("drought_hit_late", lambda d: (d.type == "가뭄") & d.rule_hit & (d.period == "late")),
    ("drought_hit_decision", lambda d: (d.type == "가뭄") & d.rule_hit & d.body.str.contains("윤허하지|따르지 않|그대로 따랐")),
    ("drought_nohit", lambda d: (d.type == "가뭄") & ~d.rule_hit & d.in_kma_episode),
    ("flood_hit_early", lambda d: (d.type == "수해") & d.rule_hit & (d.period == "early")),
    ("flood_hit_late", lambda d: (d.type == "수해") & d.rule_hit & (d.period == "late")),
    ("flood_damage", lambda d: (d.type == "수해") & d.in_kma_episode & d.body.str.contains("떠내려|무너|빠져 죽")),
    ("astro_hit", lambda d: (d.type == "천문이변") & d.rule_hit),
    ("astro_kma_only", lambda d: (d.type == "천문이변") & d.in_kma_episode & ~d.rule_hit),
    ("astro_response", lambda d: (d.type == "천문이변") & d.body.str.contains("구식|해괴|감선|피전|구언")),
    ("edge_samyeon_office", lambda d: d.body.str.contains("辭免")),
    ("edge_obituary", lambda d: d.title.str.contains("졸기") | d.body.str.contains("졸하였다")),
]


def pick(cands: pd.DataFrame, taken: set[str]) -> pd.DataFrame:
    rows = []
    for name, rule in SLOTS:
        pool = cands[rule(cands) & ~cands["article_id"].isin(taken)]
        if pool.empty:
            print(f"  slot {name}: no candidate")
            continue
        row = pool.sample(1, random_state=SEED).assign(slot=name)
        taken.add(row["article_id"].iloc[0])
        rows.append(row)
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    pool = one_row_per_article(pd.read_csv(ROOT / "out" / "sejong_pool.csv"))
    if OUT.exists() and "--force" not in sys.argv:
        raise SystemExit(f"{OUT} exists and calibration_key.md is written for it. Use --force only to redraw on purpose.")
    corpus = pd.read_csv(ROOT / "out" / "corpus" / "sillok_kda.csv.gz").fillna({"title": "", "body": ""})
    cands = with_text(pool, corpus).fillna({"title": ""})
    chosen = pick(cands, set(GUIDELINE_EXAMPLE_IDS))
    out = chosen.assign(no=range(1, len(chosen) + 1), king="세종", text_ko=chosen["body"],
                        **{c: "" for c in LABEL_COLS})
    cols = ["no", "article_id", "king", "episode_id", "type", "title", "text_ko"] + LABEL_COLS
    out[cols].to_csv(OUT, index=False, encoding="utf-8-sig")
    print(chosen[["slot", "article_id", "episode_id", "title"]].to_string(index=False))


if __name__ == "__main__":
    main()
