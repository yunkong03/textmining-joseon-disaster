"""Text, features and the keyword-rule baseline for method A (TF-IDF).

Input = title + body_clean only (methods/README.md): no episode type, no date, no hanja_terms.
Views = char n-grams (no tokenizer needed), Kiwi morphemes (optional), keyword-rule hits (scripts/rules.py,
        disaster words of every type, since the model is not told the episode type).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from rules import COMMON_LINK, LINK_RULES, RESPONSE_RULES, has_link, response_hits  # noqa: E402

CORPUS = ROOT / "out" / "corpus" / "sillok_kda_clean.csv.gz"
RULE_CODES = list(RESPONSE_RULES)  # R1..R9
ALL_LINK_WORDS = sorted({w for words in LINK_RULES.values() for w in words} | set(COMMON_LINK))
# 피해 보고(D) 단서: 규칙 기준선에서 O와 D를 가르는 데만 쓴다
DAMAGE_WORDS = ["손실", "떠내려", "침수", "무너", "빠져 죽", "물에 빠", "상하였", "손상", "흉년", "기근", "굶주"]
KEEP_TAGS = ("NNG", "NNP", "VV", "VA", "VX", "MAG", "XR", "SL", "SH")
VIEWS = ("char", "morph", "rule")


# ---------------------------------------------------------------- text
def load_corpus() -> pd.DataFrame:
    c = pd.read_csv(CORPUS, usecols=["article_id", "title", "body_clean"], dtype=str).fillna("")
    c["text"] = c["title"] + " \n " + c["body_clean"]
    return c.set_index("article_id")[["title", "text"]]


def attach_text(df: pd.DataFrame, corpus: pd.DataFrame) -> pd.DataFrame:
    out = df.drop(columns=[c for c in corpus.columns if c in df.columns]).join(corpus, on="article_id")
    missing = out["text"].isna().sum()
    if missing:
        print(f"  WARNING {missing} articles not in corpus; using empty text")
    return out.fillna({"text": "", "title": ""})


def link_any(text: str) -> bool:
    """A disaster word of any type (the model does not know the episode type)."""
    return any(w in text for w in ALL_LINK_WORDS)


# ---------------------------------------------------------------- Kiwi morphemes (optional)
_kiwi = None


def kiwi_available() -> bool:
    try:
        import kiwipiepy  # noqa: F401
        return True
    except ImportError:
        return False


def morph_tokens(texts: pd.Series) -> list[str]:
    """Nouns + verb/adjective stems + adverbs. Verbs matter here: 청하/따르/윤허/않."""
    global _kiwi
    from kiwipiepy import Kiwi
    if _kiwi is None:
        _kiwi = Kiwi()
    out = []
    for res in _kiwi.tokenize(list(texts), normalize_coda=True):
        out.append(" ".join(f"{t.form}/{t.tag[0]}" for t in res if t.tag.startswith(KEEP_TAGS)))
    return out


# ---------------------------------------------------------------- feature builder
class Features:
    """Fit on train only; transform anything. views: subset of VIEWS. 'morph' needs a precomputed df['morph']."""

    def __init__(self, views: tuple[str, ...], min_df: int = 2):
        unknown = set(views) - set(VIEWS)
        if unknown:
            raise ValueError(f"unknown views {unknown}")
        self.views = views
        self.min_df = min_df
        self.parts: dict[str, TfidfVectorizer] = {}

    def _new(self, view: str) -> TfidfVectorizer:
        if view == "char":
            return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=self.min_df,
                                   sublinear_tf=True, max_features=60000)
        return TfidfVectorizer(analyzer=str.split, min_df=self.min_df, sublinear_tf=True)

    def _column(self, view: str, df: pd.DataFrame):
        return df["text"] if view == "char" else df["morph"]

    def fit_transform(self, df: pd.DataFrame):
        mats = []
        for view in self.views:
            if view == "rule":
                mats.append(rule_matrix(df["text"]))
            else:
                self.parts[view] = self._new(view)
                mats.append(self.parts[view].fit_transform(self._column(view, df)))
        return sparse.hstack(mats).tocsr()

    def transform(self, df: pd.DataFrame):
        mats = [rule_matrix(df["text"]) if v == "rule" else self.parts[v].transform(self._column(v, df))
                for v in self.views]
        return sparse.hstack(mats).tocsr()

    def names(self) -> list[str]:
        out = []
        for view in self.views:
            if view == "rule":
                out += [f"rule:{c}" for c in RULE_CODES] + ["rule:link"]
            else:
                out += [f"{view}:{t}" for t in self.parts[view].get_feature_names_out()]
        return out


def rule_matrix(texts: pd.Series):
    rows = []
    for text in texts:
        hits = set(response_hits(text))
        rows.append([float(c in hits) for c in RULE_CODES] + [float(link_any(text))])
    return sparse.csr_matrix(np.array(rows).reshape(len(rows), len(RULE_CODES) + 1))


# ---------------------------------------------------------------- keyword-rule baseline
def rule_predict(df: pd.DataFrame, use_type: bool = False) -> pd.DataFrame:
    """Rule baseline in the evaluate.py format.

    R: a response keyword AND (a disaster word OR a ritual code R1, guideline 5-1)
    D: disaster word + damage word, no response.  O: disaster word only.  X: otherwise.
    use_type=False (default, model input rule): disaster words of every type.
    use_type=True: only the words of df['type'] (how split.csv's rule_hit was made; used by rules_gold20.py).
    """
    kinds, resps = [], []
    types = df["type"] if use_type else [None] * len(df)
    for text, ty in zip(df["text"], types):
        hits = response_hits(text)
        link = has_link(text, ty) if use_type else link_any(text)
        if hits and (link or "R1" in hits):
            kinds.append("R"); resps.append(";".join(hits))
        elif link:
            kinds.append("D" if any(w in text for w in DAMAGE_WORDS) and ty != "천문이변" else "O")
            resps.append("")
        else:
            kinds.append("X"); resps.append("")
    return pd.DataFrame({"article_id": df["article_id"].values, "article_kind": kinds, "resp_types": resps})
