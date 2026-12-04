"""Download KMA Excel per (대분류, 중분류) filter and attach categories to kma_records.csv.

KMA's bulk Excel has no category column, but the download endpoint honours lsrt/msrt filters.
"""
import io
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
KMA = ROOT / "raw" / "kma"
URL = "https://data.kma.go.kr/data/history/selectJoseonDynastyHistoryDownload.do"
UA = "Mozilla/5.0"
DELAY_SEC = 1.0
COLS = ["c0", "sillok", "vol", "king", "reign", "year_gz", "lunar_month", "lunar_day", "day_gz",
        "year", "month", "day", "dow", "seq"]
KEY = ["sillok", "vol", "year", "month", "day", "seq", "text_ko"]


def category_pairs() -> list[tuple[str, str]]:
    js = (KMA / "category_tree.js").read_text(encoding="utf-8", errors="replace")
    pairs, top = [], None
    # top-level entries are indented by 3 tabs, second level deeper; parse by nesting depth
    depth = 0
    for tok in re.finditer(r"\{|\}|nm\s*:\s*\"([^\"]+)\"", js):
        s = tok.group(0)
        if s == "{":
            depth += 1
        elif s == "}":
            depth -= 1
        elif depth == 2:
            top = tok.group(1)
        elif depth == 3 and top:
            pairs.append((top, tok.group(1)))
    return pairs


def download(lsrt: str, msrt: str) -> pd.DataFrame:
    form = {"historyName": "", "serviceSe": "F00101", "mddlClssCd": "history", "dataFormCd": "F00501",
            "pgmNo": 81, "menuNo": 494, "pageIndex": 1, "ttrojdDv": "", "lsrt": lsrt, "msrt": msrt,
            "dtlsrt": "", "startDt": "", "endDt": ""}
    req = urllib.request.Request(URL, data=urllib.parse.urlencode(form).encode("utf-8"), headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as resp:
        html = resp.read().decode("utf-8", errors="replace")
    if "<td" not in html:
        return pd.DataFrame(columns=KEY)
    raw = pd.read_html(io.StringIO(html))[0]
    raw.columns = COLS
    meta = raw.iloc[0::4].reset_index(drop=True).drop(columns="c0")
    meta["text_ko"] = raw.iloc[1::4]["sillok"].reset_index(drop=True)
    return meta


def main() -> None:
    pairs = category_pairs()
    print(f"category pairs: {len(pairs)}")
    tagged = []
    for lsrt, msrt in pairs:
        try:
            df = download(lsrt, msrt)
        except Exception as exc:
            print(f"  {lsrt}>{msrt}: FAILED {type(exc).__name__}: {exc}")
            continue
        print(f"  {lsrt}>{msrt}: {len(df)}", flush=True)
        if len(df):
            tagged.append(df.assign(cat_l=lsrt, cat_m=msrt)[KEY + ["cat_l", "cat_m"]])
        time.sleep(DELAY_SEC)
    cats = pd.concat(tagged, ignore_index=True)
    recs = pd.read_csv(KMA / "kma_records.csv")
    for c in ["vol", "year", "month", "day", "seq"]:
        cats[c] = pd.to_numeric(cats[c], errors="coerce")
        recs[c] = pd.to_numeric(recs[c], errors="coerce")
    cats.to_csv(KMA / "kma_category_rows.csv", index=False, encoding="utf-8-sig")
    finish(recs, cats)


def finish(recs: pd.DataFrame, cats: pd.DataFrame) -> None:
    """Bulk export repeats one article per category, so dedupe articles and attach multi-labels."""
    cats = cats.drop_duplicates(KEY + ["cat_l", "cat_m"])
    cats["cat"] = cats["cat_l"] + ">" + cats["cat_m"]
    labels = cats.groupby(KEY, dropna=False)["cat"].agg(lambda s: "|".join(sorted(set(s)))).reset_index()
    arts = recs.drop_duplicates(KEY).drop(columns="rec_no")
    merged = arts.merge(labels, on=KEY, how="left", validate="one_to_one")
    merged.insert(0, "art_no", range(1, len(merged) + 1))
    merged.to_csv(KMA / "kma_articles_with_category.csv", index=False, encoding="utf-8-sig")
    print(f"export rows={len(recs)} unique articles={len(arts)} untagged={merged['cat'].isna().sum()}")


def finish_from_disk() -> None:
    recs = pd.read_csv(KMA / "kma_records.csv")
    cats = pd.read_csv(KMA / "kma_category_rows.csv")
    finish(recs, cats)


if __name__ == "__main__":
    main()
