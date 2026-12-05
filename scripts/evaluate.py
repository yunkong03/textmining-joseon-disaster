"""Shared evaluation so methods A-D are scored the same way on the same fixed test set.

Gold:        labeling/annotations/test_articles.csv     (article_id, article_kind, resp_types)
Predictions: methods/<name>/predictions_test.csv        (article_id, article_kind, resp_types)
resp_types holds R codes separated by ';' (empty = none), e.g. 'R1;R6'.

Scores
  article_kind: accuracy and macro F1 over O/D/R/X
  resp_types:   per-code precision/recall/F1 (multi-label), macro F1 over codes present in gold, micro F1
Writes methods/<name>/eval_test.json and methods/<name>/errors_test.csv.

Usage: python3 scripts/evaluate.py methods/A_tfidf [--gold path]
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GOLD = ROOT / "labeling" / "annotations" / "test_articles.csv"
KINDS = ["O", "D", "R", "X"]
RESP_CODES = ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R0"]
REQUIRED = ["article_id", "article_kind", "resp_types"]


def codes(cell: str) -> set[str]:
    return {c.strip().upper() for c in str(cell).replace(",", ";").split(";") if c.strip()}


def load(path: Path, role: str) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"{role} file not found: {path}")
    df = pd.read_csv(path, dtype=str).fillna("")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"{role} file {path} lacks columns {missing}")
    if df["article_id"].duplicated().any():
        raise SystemExit(f"{role} file {path} has duplicate article_id rows")
    bad = set(df["article_kind"].str.strip()) - set(KINDS)
    if bad:
        raise SystemExit(f"{role} file {path} has article_kind values outside {KINDS}: {sorted(bad)}")
    return df.set_index("article_id")


def align(gold: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    missing = gold.index.difference(pred.index)
    if len(missing):
        raise SystemExit(f"predictions miss {len(missing)} test articles, e.g. {list(missing[:5])}")
    return gold.join(pred, lsuffix="_gold", rsuffix="_pred", how="left")


def kind_scores(df: pd.DataFrame) -> dict:
    y, p = df["article_kind_gold"], df["article_kind_pred"]
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, labels=KINDS, average="macro", zero_division=0)}


def resp_scores(df: pd.DataFrame) -> dict:
    gold = [codes(c) for c in df["resp_types_gold"]]
    pred = [codes(c) for c in df["resp_types_pred"]]
    y = pd.DataFrame([[int(c in g) for c in RESP_CODES] for g in gold], columns=RESP_CODES)
    p = pd.DataFrame([[int(c in s) for c in RESP_CODES] for s in pred], columns=RESP_CODES)
    present = [c for c in RESP_CODES if y[c].sum() > 0]
    prec, rec, f1, support = precision_recall_fscore_support(y, p, labels=None, zero_division=0)
    per_code = {c: {"precision": prec[i], "recall": rec[i], "f1": f1[i], "support": int(support[i])}
                for i, c in enumerate(RESP_CODES)}
    macro = sum(per_code[c]["f1"] for c in present) / len(present) if present else float("nan")
    micro = f1_score(y.values, p.values, average="micro", zero_division=0)
    return {"macro_f1_present_codes": macro, "micro_f1": micro, "per_code": per_code}


def error_rows(df: pd.DataFrame) -> pd.DataFrame:
    kind_wrong = df["article_kind_gold"] != df["article_kind_pred"]
    resp_wrong = [codes(g) != codes(p) for g, p in zip(df["resp_types_gold"], df["resp_types_pred"])]
    return df[kind_wrong | pd.Series(resp_wrong, index=df.index)][
        ["article_kind_gold", "article_kind_pred", "resp_types_gold", "resp_types_pred"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("method_dir", type=Path)
    ap.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    args = ap.parse_args()
    gold = load(args.gold, "gold")
    pred = load(args.method_dir / "predictions_test.csv", "prediction")
    df = align(gold, pred)
    result = {"n_test": len(df), "article_kind": kind_scores(df), "resp_types": resp_scores(df)}
    (args.method_dir / "eval_test.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    errors = error_rows(df)
    errors.to_csv(args.method_dir / "errors_test.csv", encoding="utf-8-sig")
    k, r = result["article_kind"], result["resp_types"]
    print(f"{args.method_dir.name}: n={len(df)} | kind acc {k['accuracy']:.3f} macroF1 {k['macro_f1']:.3f} | "
          f"resp macroF1 {r['macro_f1_present_codes']:.3f} microF1 {r['micro_f1']:.3f} | errors {len(errors)}")


if __name__ == "__main__":
    main()
