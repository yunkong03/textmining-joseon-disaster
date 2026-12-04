"""Shared sampling helpers for the calibration set (12) and the train/test split (13)."""
import pandas as pd

GUIDELINE_EXAMPLE_IDS = {  # labeling/guideline.md section 6; never reuse them as calibration or test items
    "kda_12507012_004", "kda_12507008_002", "kda_12507025_003", "kda_12506024_003",
    "kda_12507001_002", "kda_12507003_001", "kda_10106007_002", "kda_10106002_008",
}
REFORM_REIGN = 18  # 1436 의정부서사제: period split used for stratification only
MIN_CHARS, MAX_CHARS = 60, 1800  # keep items readable in one sitting


def one_row_per_article(pool: pd.DataFrame) -> pd.DataFrame:
    """An article may sit in two overlapping episodes; keep the first, prefer the one where it is rule-hit."""
    ranked = pool.sort_values(["article_id", "rule_hit", "in_kma_episode"], ascending=[True, False, False])
    out = ranked.drop_duplicates("article_id").copy()
    out["period"] = (out["reign"] >= REFORM_REIGN).map({False: "early", True: "late"})
    return out


def with_text(pool: pd.DataFrame, corpus: pd.DataFrame) -> pd.DataFrame:
    text = corpus.set_index("article_id")["body"]
    out = pool.join(text, on="article_id")
    return out[out["body"].str.len().between(MIN_CHARS, MAX_CHARS)]
