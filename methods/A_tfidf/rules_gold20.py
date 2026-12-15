"""Keyword-rule baseline on the 20 already-judged articles (calibration 12 + guideline examples A-H).

Gold = rules_gold20/gold20.csv (reference judgments from labeling/calibration_key.md and labeling/guideline.md 6).
These articles were seen while writing the rules and the guideline, so the score is optimistic:
use it only to see *where* the rules go wrong, before the real train/test labels exist.

Usage:
    python3 methods/A_tfidf/rules_gold20.py
Writes rules_gold20/predictions_test.csv, eval_test.json, errors_test.csv (via scripts/evaluate.py).
"""
from __future__ import annotations

import subprocess
import sys

import pandas as pd

from features import HERE, ROOT, attach_text, load_corpus, rule_predict

OUT = HERE / "rules_gold20"
GOLD = OUT / "gold20.csv"


def main() -> None:
    gold = pd.read_csv(GOLD, dtype=str).fillna("")
    df = attach_text(gold[["article_id", "type"]], load_corpus())
    rule_predict(df, use_type=True).to_csv(OUT / "predictions_test.csv", index=False)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate.py"), str(OUT), "--gold", str(GOLD)], check=True)


if __name__ == "__main__":
    main()
