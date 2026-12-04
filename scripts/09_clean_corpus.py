"""Shared cleaning for the sillok corpus, so every method (A-D) reads the same text.

Fixes scraping noise and separates hanja glosses; it does NOT tokenize (each method tokenizes on its own).
  1. footnote markers left by the site: '성조(聖祖) 005) 를' -> '성조(聖祖) 를'
  2. a space inserted before a particle where a link tag was removed: '경원부 에' -> '경원부에'
     Unambiguous particles are always joined; 이/가/은/도 are joined only right after a ')' gloss,
     because they also occur as standalone words ('이 일', '가 보라').
  3. hanja glosses: '감선(減膳)' -> body_clean '감선', hanja_terms '감선:減膳'
Original body is kept unchanged.

Usage: python3 09_clean_corpus.py [code]      (default kda)
Output: out/corpus/sillok_<code>_clean.csv.gz  (+ body_clean, hanja_terms columns)
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "out" / "corpus"

HAN = r"㐀-䶿一-鿿豈-﫿"
FOOTNOTE_RE = re.compile(r"\s?\b\d{3}\)")
GLOSS_RE = re.compile(rf"([가-힣]+)\(([{HAN}·,\s]+)\)")
GLOSS_ONLY_RE = re.compile(rf"\(([{HAN}·,\s]+)\)")
NEXT = r"(?=[\s.,!?\"'’”)」〉]|$)"
ALWAYS_JOIN = "에게|에서|으로|에|을|를|의|는|로|와|과"
AFTER_GLOSS_JOIN = "이|가|은|도"
SPACE_PARTICLE_RE = re.compile(rf"(?<=[가-힣)])\s+(?=(?:{ALWAYS_JOIN}){NEXT})")
SPACE_PARTICLE_AFTER_GLOSS_RE = re.compile(rf"(?<=\))\s+(?=(?:{AFTER_GLOSS_JOIN}){NEXT})")
MULTISPACE_RE = re.compile(r"\s+")


def hanja_terms(text: str) -> str:
    return ";".join(f"{ko}:{han.strip()}" for ko, han in GLOSS_RE.findall(text))


def clean(text: str) -> str:
    text = FOOTNOTE_RE.sub("", text)
    text = SPACE_PARTICLE_AFTER_GLOSS_RE.sub("", text)
    text = SPACE_PARTICLE_RE.sub("", text)
    text = GLOSS_ONLY_RE.sub("", text)
    return MULTISPACE_RE.sub(" ", text).strip()


def report(before: pd.Series, after: pd.Series) -> None:
    def count(series: pd.Series, pattern: re.Pattern) -> int:
        return int(series.str.count(pattern.pattern).sum())
    print(f"footnote markers: {count(before, FOOTNOTE_RE)} -> {count(after, FOOTNOTE_RE)}")
    print(f"space before particle: {count(before, SPACE_PARTICLE_RE)} -> {count(after, SPACE_PARTICLE_RE)}")
    print(f"hanja glosses: {count(before, GLOSS_ONLY_RE)} -> {count(after, GLOSS_ONLY_RE)}")


def main() -> None:
    code = sys.argv[1] if len(sys.argv) > 1 else "kda"
    src = CORPUS / f"sillok_{code}.csv.gz"
    if not src.exists():
        raise SystemExit(f"missing {src}; run 08_crawl_reign.py first")
    df = pd.read_csv(src).fillna({"title": "", "body": ""})
    out = df.assign(body_clean=df["body"].map(clean), hanja_terms=df["body"].map(hanja_terms))
    report(df["body"], out["body_clean"])
    dst = CORPUS / f"sillok_{code}_clean.csv.gz"
    out.to_csv(dst, index=False, compression="gzip")
    print(f"wrote {len(out)} rows -> {dst}")
    for _, r in out.sample(3, random_state=0).iterrows():
        print(f"\n{r.article_id}\n  before: {r.body[:160]}\n  after:  {r.body_clean[:160]}\n  hanja:  {r.hanja_terms[:120]}")


if __name__ == "__main__":
    main()
