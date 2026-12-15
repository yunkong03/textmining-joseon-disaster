"""기상청 '실록 기상기록'의 세종 기사 전체(모든 분류)를 실록 코퍼스 기사 ID에 맞춘다 → in_kma_db, kma_cat

질문 ④(기상청 DB에 없는 대응)를 사건 정의용 363건(in_kma_episode)이 아니라 DB 전체 기준으로 세기 위한 표.
모델 입력에는 쓰지 않는다. 판정이 끝난 뒤 분석 기준으로만 붙인다.

맞추는 순서
  1. id   : 날짜 + 같은 날 순서로 만든 ID가 코퍼스에 있고 본문도 비슷함
  2. day  : 같은 날 기사 중 본문이 가장 비슷한 것 (순서 번호가 다른 경우)
  3. month: 같은 달 기사 중 본문이 가장 비슷한 것 (날짜가 0·30 등으로 어긋난 경우)
  윤달은 기상청이 '윤0/윤1'처럼 적어 월 번호를 믿을 수 없으므로, 재위년마다 코퍼스의 윤달 번호를 쓴다.

Usage: python3 scripts/16_kma_db_match.py
Output: out/kma_db_match.csv (기상청 기사 1행), out/kma_db_by_article.csv (실록 기사 1행: in_kma_db, kma_cat)
"""
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

from sillok_ids import make_id

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
MIN_SIM = {"id": 0.3, "day": 0.5, "month": 0.6}


def sim(a: str, b: str) -> float:
    a, b = a[:300], b[:300]
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def main() -> None:
    k = pd.read_csv(ROOT / "raw" / "kma" / "kma_articles_with_category.csv")
    k = k[k["king"] == "세종"].reset_index(drop=True)
    k["cat"] = k["cat"].fillna("")
    k["text_ko"] = k["text_ko"].fillna("")
    k["reign_n"] = pd.to_numeric(k["reign"].replace("즉위", 0), errors="coerce").fillna(-1).astype(int)  # 재위년이 잘못 적힌 행은 -1 → 못 맞춤

    c = pd.read_csv(ROOT / "out" / "corpus" / "sillok_kda_clean.csv.gz")
    c["text"] = c["body"].fillna("")  # 기상청 text_ko는 본문만 담고 있어 제목은 빼고 비교
    text_of = c.set_index("article_id")["text"]
    leap_month = c[c["leap"]].groupby("reign")["month"].first().to_dict()
    by_day = {key: g for key, g in c.groupby(["reign", "leap", "month", "day"])}
    by_month = {key: g for key, g in c.groupby(["reign", "leap", "month"])}

    rows = []
    for r in k.itertuples():
        lm = str(r.lunar_month)
        leap = "윤" in lm
        month = leap_month.get(r.reign_n) if leap else int(lm)
        if r.reign_n < 0:
            month = None
        day = int(r.lunar_day)
        seq = int(r.seq) if pd.notna(r.seq) else 0
        found, how, score = None, "", 0.0
        if month is not None:
            aid = make_id("kda", r.reign_n, month, leap, day, seq)
            if aid in text_of.index:
                s = sim(r.text_ko, text_of[aid])
                if s >= MIN_SIM["id"]:
                    found, how, score = aid, "id", s
            for level, key, table in [("day", (r.reign_n, leap, month, day), by_day),
                                      ("month", (r.reign_n, leap, month), by_month)]:
                if found or key not in table:
                    continue
                g = table[key]
                scores = [sim(r.text_ko, t) for t in g["text"]]
                best = max(range(len(scores)), key=scores.__getitem__)
                if scores[best] >= MIN_SIM[level]:
                    found, how, score = g["article_id"].iloc[best], level, scores[best]
        rows.append({"art_no": r.art_no, "kma_date": f"{r.reign}-{lm}-{r.lunar_day}-{r.seq}", "cat": r.cat,
                     "article_id": found, "match": how or "none", "similarity": round(score, 3),
                     "kma_text": r.text_ko[:60]})

    m = pd.DataFrame(rows)
    m.to_csv(OUT / "kma_db_match.csv", index=False, encoding="utf-8-sig")
    print("기상청 세종 기사:", len(m))
    print("맞춘 방법:", m["match"].value_counts().to_dict())

    ok = m.dropna(subset=["article_id"])
    art = ok.groupby("article_id").agg(
        kma_cat=("cat", lambda s: "|".join(sorted({x for v in s for x in v.split("|") if x}))),
        kma_rows=("art_no", "size")).reset_index()
    art["in_kma_db"] = True
    art.to_csv(OUT / "kma_db_by_article.csv", index=False, encoding="utf-8-sig")
    print("기상청에 있는 실록 기사(중복 제거):", len(art))


if __name__ == "__main__":
    main()
