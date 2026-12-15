"""Method A: TF-IDF + logistic regression / linear SVM.

Tasks, scored by scripts/evaluate.py:
  1. main:      is the article a response (R) or not (O/D/X)?   -> binary classifier, R-vs-rest F1 + accuracy
  2. reference: O / D / X for the non-R articles                -> small classifier trained on non-R articles
  3. resp_types R1..R9, R0 (multi-label, only for articles predicted R)

Input is title + body_clean only (no episode type, date or hanja; methods/README.md).
Train labels are the LLM labels of the 600 train articles; the human test gold is never read here.
Model selection: 5-fold CV on the train articles, by R-vs-rest F1 (ties: accuracy, then resp micro F1).
    python3 scripts/evaluate.py methods/A_tfidf          (best model by CV)
    python3 scripts/evaluate.py methods/A_tfidf/lr       (best logistic regression)
    python3 scripts/evaluate.py methods/A_tfidf/svm      (best linear SVM)
    python3 scripts/evaluate.py methods/A_tfidf/svm_norule   (best SVM without keyword-rule features; also lr_norule)

Usage:
    python3 methods/A_tfidf/run.py               # CV + test predictions (600 train articles)
    python3 methods/A_tfidf/run.py --batch base  # only the first 300 train articles (to see what the extra 300 add)
    python3 methods/A_tfidf/run.py --pool        # + classify every article in out/sejong_pool.csv
    python3 methods/A_tfidf/run.py --no-morph    # skip Kiwi morphemes (char n-grams only)
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from features import ROOT, Features, attach_text, kiwi_available, load_corpus, morph_tokens, rule_predict

sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import RESP_CODES, codes, kind_scores, resp_scores  # noqa: E402

HERE = Path(__file__).resolve().parent
SEED = 20261205
DEFAULT_TRAIN_GOLD = ROOT / "labeling" / "annotations" / "llm_draft" / "train_cli_claude-opus-5-5_few_v0.3_articles.csv"
MIN_POS = 3          # a resp code needs >= this many positive train articles to get its own classifier
C_GRID = [0.3, 1.0, 3.0]
VIEW_SETS = [  # without "rule": text only, the same starting line as methods B and C
    ("char",),
    ("morph",),
    ("char", "morph"),
    ("char", "rule"),
    ("morph", "rule"),
    ("char", "morph", "rule"),
]
SORT_KEYS = ["r_f1", "r_acc", "resp_micro_f1"]


# ---------------------------------------------------------------- data
def load_labeled(split_path: Path, gold_path: Path, corpus: pd.DataFrame, batch: str):
    split = pd.read_csv(split_path, dtype=str)
    gold = pd.read_csv(gold_path, dtype=str).fillna("")
    if gold["article_id"].duplicated().any():
        n = gold["article_id"].duplicated().sum()
        print(f"  WARNING train gold has {n} duplicate article_id rows; keeping the first")
        gold = gold.drop_duplicates("article_id")
    test_ids = set(split.loc[split["split"] == "test", "article_id"])
    leak = test_ids & set(gold["article_id"])
    if leak:
        raise SystemExit(f"train gold contains {len(leak)} TEST articles, e.g. {sorted(leak)[:3]}. Stop.")
    tr_split = split[split["split"] == "train"]
    if batch != "all":
        if "batch" not in split.columns:
            raise SystemExit(f"{split_path} has no batch column; use --batch all")
        tr_split = tr_split[tr_split["batch"] == batch]
    outside = set(gold["article_id"]) - set(split.loc[split["split"] == "train", "article_id"])
    if outside:
        print(f"  note: {len(outside)} gold articles are not train articles of split.csv; ignored")
    train = tr_split[["article_id"]].merge(gold[["article_id", "article_kind", "resp_types"]], on="article_id")
    if len(train) < len(tr_split):
        print(f"  note: {len(tr_split) - len(train)} train articles have no label yet; training on {len(train)}")
    test = split.loc[split["split"] == "test", ["article_id"]]
    return attach_text(train.reset_index(drop=True), corpus), attach_text(test.reset_index(drop=True), corpus)


# ---------------------------------------------------------------- model
def make_clf(model: str, C: float):
    if model == "lr":
        return LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
    return LinearSVC(C=C, class_weight="balanced", max_iter=20000)


class AModel:
    """R-vs-rest classifier + O/D/X classifier for non-R + one binary classifier per frequent resp code."""

    def __init__(self, views, model, C):
        self.views, self.model, self.C = tuple(views), model, C

    def fit(self, df: pd.DataFrame):
        self.feat = Features(self.views)
        X = self.feat.fit_transform(df)
        r = df["article_kind"].eq("R").to_numpy()
        self.is_r = make_clf(self.model, self.C).fit(X, r)
        rest = df.loc[~r, "article_kind"]
        self.rest_classes = sorted(rest.unique())
        self.rest = make_clf(self.model, self.C).fit(X[~r], rest) if len(self.rest_classes) > 1 else None
        gold = [codes(c) for c in df.loc[r, "resp_types"]]
        self.resp = {}
        for code in RESP_CODES:
            y = np.array([code in g for g in gold])
            if y.sum() >= MIN_POS and (~y).sum() >= 1:
                self.resp[code] = make_clf(self.model, self.C).fit(X[r], y)
        # rare codes fall back to the keyword rule, but only when the model may use rules at all
        self.rule_codes = [c for c in RESP_CODES if c not in self.resp] if "rule" in self.views else []
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self.feat.transform(df)
        score_r = self.is_r.decision_function(X)  # > 0 means R
        is_r = score_r > 0
        other = self.rest.predict(X) if self.rest is not None else np.full(len(df), self.rest_classes[0])
        kind = np.where(is_r, "R", other)
        code_scores = {c: clf.decision_function(X) for c, clf in self.resp.items()}
        rules = rule_predict(df)["resp_types"].map(codes) if self.rule_codes else None
        resp = []
        for i in range(len(df)):
            if not is_r[i]:
                resp.append(""); continue
            got = {c for c, s in code_scores.items() if s[i] > 0}
            if rules is not None:
                got |= {c for c in rules.iloc[i] if c in self.rule_codes}
            if not got and code_scores:  # an R article has at least one response type
                got = {max(code_scores, key=lambda c: code_scores[c][i])}
            resp.append(";".join(c for c in RESP_CODES if c in got))
        return pd.DataFrame({"article_id": df["article_id"].values, "article_kind": kind, "resp_types": resp,
                             "score_R": score_r})


# ---------------------------------------------------------------- CV
def score(gold: pd.DataFrame, pred: pd.DataFrame) -> dict:
    df = gold.set_index("article_id")[["article_kind", "resp_types"]].join(
        pred.set_index("article_id")[["article_kind", "resp_types"]], lsuffix="_gold", rsuffix="_pred")
    g, p = df["article_kind_gold"].eq("R"), df["article_kind_pred"].eq("R")
    prec, rec, f1, _ = precision_recall_fscore_support(g, p, average="binary", zero_division=0)
    k, r = kind_scores(df), resp_scores(df)
    return {"r_f1": f1, "r_precision": prec, "r_recall": rec, "r_acc": accuracy_score(g, p),
            "resp_micro_f1": r["micro_f1"], "resp_macro_f1": r["macro_f1_present_codes"],
            "kind_macro_f1": k["macro_f1"]}


def folds(y: pd.Series):
    n = int(max(2, min(5, y.value_counts().min())))
    return StratifiedKFold(n_splits=n, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y)


def cross_validate(train: pd.DataFrame, views, model, C) -> dict:
    oof = []
    for tr, va in folds(train["article_kind"]):
        m = AModel(views, model, C).fit(train.iloc[tr])
        oof.append(m.predict(train.iloc[va]))
    return score(train, pd.concat(oof))


# ---------------------------------------------------------------- outputs
def write_preds(pred: pd.DataFrame, folder: Path, note: dict):
    folder.mkdir(parents=True, exist_ok=True)
    pred[["article_id", "article_kind", "resp_types"]].to_csv(folder / "predictions_test.csv", index=False,
                                                              encoding="utf-8-sig")
    (folder / "config.json").write_text(json.dumps(note, ensure_ascii=False, indent=2), encoding="utf-8")


def top_features(m: AModel, k: int = 20) -> pd.DataFrame:
    names = np.array(m.feat.names())
    rows = []

    def add(task, label, w):
        for rank, j in enumerate(np.argsort(-w)[:k], 1):
            rows.append({"task": task, "label": label, "rank": rank, "feature": names[j], "weight": w[j]})

    add("is_R", "R", m.is_r.coef_[0])
    add("is_R", "not R", -m.is_r.coef_[0])
    for code, clf in m.resp.items():
        add("resp", code, clf.coef_[0])
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=Path, default=ROOT / "labeling" / "split.csv")
    ap.add_argument("--train-gold", type=Path, default=DEFAULT_TRAIN_GOLD)
    ap.add_argument("--batch", choices=["all", "base", "extra"], default="all",
                    help="train articles to use: all 600, the first 300 (base) or the added 300 (extra)")
    ap.add_argument("--out", type=Path, default=HERE)
    ap.add_argument("--pool", action="store_true", help="also classify every article in out/sejong_pool.csv")
    ap.add_argument("--fit-all", action="store_true",
                    help="for --pool: refit on train+test gold (only AFTER the test score is final)")
    ap.add_argument("--test-gold", type=Path, default=ROOT / "labeling" / "annotations" / "test_articles.csv")
    ap.add_argument("--no-morph", action="store_true")
    args = ap.parse_args()

    for p in (args.split, args.train_gold):
        if not p.exists():
            raise SystemExit(f"missing {p}")

    t0 = time.time()
    corpus = load_corpus()
    train, test = load_labeled(args.split, args.train_gold, corpus, args.batch)
    print(f"train {len(train)} ({args.batch}) | test {len(test)} | "
          f"kind counts {train['article_kind'].value_counts().to_dict()}")

    use_morph = not args.no_morph and kiwi_available()
    if not use_morph:
        print("  Kiwi off (pip install kiwipiepy to enable morpheme views)")
    view_sets = [v for v in VIEW_SETS if use_morph or "morph" not in v]
    if use_morph:
        train["morph"] = morph_tokens(train["text"]); test["morph"] = morph_tokens(test["text"])

    # 1) keyword rule on the same text (no training): a reference row in the CV table
    rows = [{"model": "rules", "views": "-", "C": None, **score(train, rule_predict(train))}]

    # 2) TF-IDF grid, 5-fold CV on train only
    for views, model, C in itertools.product(view_sets, ["lr", "svm"], C_GRID):
        s = cross_validate(train, views, model, C)
        rows.append({"model": model, "views": "+".join(views), "C": C, **s})
        print(f"  {model:3s} C={C:<4} {'+'.join(views):16s} R-F1 {s['r_f1']:.3f} acc {s['r_acc']:.3f} "
              f"respMicroF1 {s['resp_micro_f1']:.3f}")
    cv = pd.DataFrame(rows).sort_values(SORT_KEYS, ascending=False)
    args.out.mkdir(parents=True, exist_ok=True)
    cv.to_csv(args.out / "cv_results.csv", index=False, encoding="utf-8-sig")
    print(f"  keyword rule on train: R-F1 {rows[0]['r_f1']:.3f} acc {rows[0]['r_acc']:.3f}")

    # 3) refit the best LR and SVM on all train articles; predict test.
    #    lr/, svm/: any view set.  lr_norule/, svm_norule/: text views only (no keyword-rule features),
    #    for a fair comparison with methods B and C.
    best = {}
    with_rule = cv["views"].str.contains("rule")
    for model, folder, rows_ok in [("lr", "lr", True), ("svm", "svm", True),
                                   ("lr", "lr_norule", ~with_rule), ("svm", "svm_norule", ~with_rule)]:
        r = cv[(cv["model"] == model) & rows_ok].iloc[0]
        views = tuple(r["views"].split("+"))
        m = AModel(views, model, float(r["C"])).fit(train)
        note = {"model": model, "views": views, "C": float(r["C"]), "train_batch": args.batch,
                "uses_keyword_rules": "rule" in views,
                "cv": {k: float(r[k]) for k in ["r_f1", "r_precision", "r_recall", "r_acc", "resp_micro_f1"]},
                "n_train": len(train), "resp_learned": sorted(m.resp), "resp_by_rule": m.rule_codes}
        write_preds(m.predict(test), args.out / folder, note)
        if folder in ("lr", "svm"):
            best[model] = (tuple(r[SORT_KEYS]), m, note)

    win = max(best, key=lambda k: best[k][0])
    _, m, note = best[win]
    write_preds(m.predict(test), args.out, {**note, "chosen_by": "5-fold CV on train, R-vs-rest F1"})
    top_features(best["lr"][1]).to_csv(args.out / "top_features.csv", index=False, encoding="utf-8-sig")
    print(f"\nbest by CV: {win} {'+'.join(note['views'])} C={note['C']} -> {args.out / 'predictions_test.csv'}")

    # 4) optional: classify the whole candidate pool (one prediction per article, joined to episode x article rows)
    if args.pool:
        fit_df = train
        if args.fit_all:
            tg = pd.read_csv(args.test_gold, dtype=str).fillna("")
            extra = test.merge(tg[["article_id", "article_kind", "resp_types"]], on="article_id")
            fit_df = pd.concat([train, extra], ignore_index=True)
            m = AModel(note["views"], note["model"], note["C"]).fit(fit_df)
        pool = pd.read_csv(ROOT / "out" / "sejong_pool.csv", dtype={"article_id": str})
        arts = attach_text(pool[["article_id"]].drop_duplicates().reset_index(drop=True), corpus)
        if "morph" in note["views"]:
            arts["morph"] = morph_tokens(arts["text"])
        pred = m.predict(arts)
        out = pool[["episode_id", "type", "article_id", "reign", "month", "day", "title"]].merge(
            pred, on="article_id", how="left")
        out.to_csv(args.out / "predictions_pool.csv", index=False, encoding="utf-8-sig")
        print(f"pool: {len(out)} rows / {len(arts)} articles, kind {pred['article_kind'].value_counts().to_dict()} "
              f"(fit on {len(fit_df)})")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
