"""Fleiss' kappa across annotators on the calibration sheet.

Reads labeling/calibration_*.csv (excluding calibration_12.csv itself), one file per annotator.
Reports kappa for article_kind, link_basis, king_decision, and each response code as yes/no,
then lists articles where annotators disagree on article_kind or resp_types.
Usage: python3 07_agreement.py
"""
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "labeling"
RESP_CODES = ["R0", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9"]
CATEGORICAL = ["article_kind", "link_basis", "king_decision"]
MIN_ANNOTATORS = 2


def fleiss_kappa(labels_per_item: list[list[str]]) -> float:
    """labels_per_item: one list of annotator labels per item, same annotator count for every item."""
    n = len(labels_per_item[0])
    cats = sorted({c for item in labels_per_item for c in item})
    counts = [Counter(item) for item in labels_per_item]
    p_item = [(sum(c[k] ** 2 for k in cats) - n) / (n * (n - 1)) for c in counts]
    total = n * len(labels_per_item)
    p_cat = [sum(c[k] for c in counts) / total for k in cats]
    p_bar, p_e = sum(p_item) / len(p_item), sum(p ** 2 for p in p_cat)
    return float("nan") if p_e == 1 else (p_bar - p_e) / (1 - p_e)


def load_annotators() -> dict[str, pd.DataFrame]:
    files = [p for p in sorted(LAB.glob("calibration_*.csv")) if p.name != "calibration_12.csv"]
    sheets = {}
    for p in files:
        df = pd.read_csv(p, dtype=str).fillna("")
        if df["article_kind"].str.strip().eq("").any():
            raise ValueError(f"{p.name}: article_kind is blank in some rows; finish labeling first")
        sheets[p.stem.removeprefix("calibration_")] = df.set_index("article_id")
    if len(sheets) < MIN_ANNOTATORS:
        raise SystemExit(f"need >= {MIN_ANNOTATORS} annotator files (labeling/calibration_<name>.csv), found {len(sheets)}")
    return sheets


def codes(cell: str) -> set[str]:
    return {c.strip().upper() for c in cell.replace(",", ";").split(";") if c.strip()}


def main() -> None:
    sheets = load_annotators()
    names = list(sheets)
    ids = list(next(iter(sheets.values())).index)
    print(f"annotators: {names} | items: {len(ids)}")
    for col in CATEGORICAL:
        items = [[sheets[a].at[i, col].strip() or "(blank)" for a in names] for i in ids]
        if len({x for item in items for x in item}) == 1:
            print(f"  {col:14s} kappa = n/a (every label identical: {items[0][0]})")
            continue
        print(f"  {col:14s} kappa = {fleiss_kappa(items):.2f}")
    for code in RESP_CODES:
        items = [["Y" if code in codes(sheets[a].at[i, "resp_types"]) else "N" for a in names] for i in ids]
        if all(set(x) == {"N"} for x in items):
            continue
        print(f"  resp {code:9s} kappa = {fleiss_kappa(items):.2f}")
    print("\n=== disagreements to discuss ===")
    for i in ids:
        kinds = {a: sheets[a].at[i, "article_kind"] for a in names}
        resp = {a: ";".join(sorted(codes(sheets[a].at[i, "resp_types"]))) for a in names}
        if len(set(kinds.values())) > 1 or len(set(resp.values())) > 1:
            print(f"{i}: kind={kinds} resp={resp}")


if __name__ == "__main__":
    main()
