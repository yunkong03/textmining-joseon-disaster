"""B5. B 예측으로 본 질문 ①~④ 미리보기 (D 설계 참고용, 인사이트 확정용 아님)

- 입력: <모델>/predictions_all.csv (B4), out/kma_db_by_article.csv (scripts/16), out/sejong_pool.csv
- 집계 단위: 기사 × 코드 (한 기사에 R5;R6이면 R5 1개, R6 1개). 축: 하늘 R1~R4 / 백성 R5·R6·R7·R9 / 기타 R8·R0
- B는 R을 과다 예측한다(풀 정밀도 추정 ~.5). 건수보다 비율의 방향만 본다.
- 출력: <모델>/preview_tables.csv(긴 표), 화면 출력

실행: methods/B_embedding 폴더에서  python B5_insight_preview.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

B_DIR = Path(__file__).resolve().parent
ROOT = B_DIR.parent.parent
HEAVEN = {"R1", "R2", "R3", "R4"}
PEOPLE = {"R5", "R6", "R7", "R9"}
AFTER_MONTHS = 12  # 풀 밖 기사를 직전 사건의 '재해 후'로 볼 최대 간격
FAMINE = ["흉년", "기근", "굶주", "주린", "기민", "진휼", "구휼", "진제"]

corpus = pd.read_csv(ROOT / "out" / "corpus" / "sillok_kda_clean.csv.gz", usecols=["article_id", "reign", "leap", "month", "body"])
months = sorted(set(zip(corpus["reign"], corpus["month"], corpus["leap"])))
m_index = {k: i for i, k in enumerate(months)}
corpus["m_idx"] = [m_index[k] for k in zip(corpus["reign"], corpus["month"], corpus["leap"])]
corpus["famine_word"] = corpus["body"].fillna("").map(lambda t: any(w in t for w in FAMINE))

pool = pd.read_csv(ROOT / "out" / "sejong_pool.csv")
pool["m_idx"] = [m_index[k] for k in zip(pool["reign"], pool["month"], pool["leap"])]
ep_end = pool.groupby(["episode_id", "type"])["m_idx"].max().reset_index()  # 사건 창의 마지막 달

kma = pd.read_csv(ROOT / "out" / "kma_db_by_article.csv")


def after_episode(m):
    """풀 밖 기사: 직전에 끝난 사건과 몇 달 뒤인가."""
    prev = ep_end[ep_end["m_idx"] < m]
    if prev.empty:
        return pd.Series({"after_type": None, "after_gap": np.nan})
    last = prev.loc[prev["m_idx"].idxmax()]
    return pd.Series({"after_type": last["type"], "after_gap": m - last["m_idx"]})


def code_rows(df):
    """R 기사 → 기사 × 코드 행."""
    r = df[df["article_kind"] == "R"].copy()
    r["code"] = r["resp_types"].str.split(";")
    r = r.explode("code")
    r = r[r["code"].notna() & (r["code"] != "")].reset_index(drop=True)
    r["axis_code"] = np.where(r["code"].isin(HEAVEN), "하늘", np.where(r["code"].isin(PEOPLE), "백성", "기타"))
    return r


def share(r, by):
    t = pd.crosstab(r[by], r["axis_code"])
    out = (t.div(t.sum(axis=1), axis=0) * 100).round(1)
    out["코드 수"] = t.sum(axis=1)
    return out[[c for c in ["하늘", "백성", "기타", "코드 수"] if c in out.columns]]


tables = []
for name in ["d2v", "w2v", "ft", "rule"]:
    if name == "rule":  # 키워드 규칙: 대응 단어 + 재해 단어(유형 구분 없음)면 R, 코드는 걸린 대응 단어의 코드
        df = pd.read_csv(B_DIR / "d2v" / "predictions_all.csv", keep_default_na=False)
        df["article_kind"] = np.where(df["rule_hit_any"].astype(str).eq("True"), "R", "X")
        df["resp_types"] = np.where(df["article_kind"] == "R", df["rule_resp_any"], "")
        (B_DIR / "rule").mkdir(exist_ok=True)
    else:
        df = pd.read_csv(B_DIR / name / "predictions_all.csv", keep_default_na=False)
    df["in_pool"] = df["in_pool"].astype(str).eq("True")
    df = df.merge(corpus[["article_id", "m_idx", "famine_word"]], on="article_id")
    df = df.merge(kma[["article_id", "in_kma_db", "kma_cat"]], on="article_id", how="left")
    df["in_kma_db"] = df["in_kma_db"].fillna(False).astype(bool)
    out_mask = ~df["in_pool"]
    df.loc[out_mask, ["after_type", "after_gap"]] = df.loc[out_mask, "m_idx"].apply(after_episode).values
    df.to_csv(B_DIR / name / "predictions_all_meta.csv", index=False, encoding="utf-8-sig")
    rc = code_rows(df)
    print(f"\n==================== [{name}] ====================")
    print(f"R 예측 기사 {int((df['article_kind'] == 'R').sum()):,}건 → 기사×코드 {len(rc):,}행")

    # ① 재해 유형별 (풀 안). 사건이 겹친 기사는 유형마다 한 번씩
    p = rc[rc["in_pool"]].assign(type=lambda d: d["types"].str.split(";")).explode("type").reset_index(drop=True)
    t1 = share(p, "type")
    print("\n① 재해 유형별 하늘/백성 (풀 안, %)\n", t1.to_string())

    # ② 재해 중 vs 재해 후
    def phase(row):
        if row["in_pool"]:
            return "재해 중(풀)"
        if pd.notna(row["after_gap"]) and row["after_gap"] <= AFTER_MONTHS:
            return f"재해 후 {AFTER_MONTHS}개월 이내"
        return "사건과 먼 시기"
    rc["phase"] = rc.apply(phase, axis=1)
    t2 = share(rc, "phase")
    print("\n② 재해 중 vs 재해 후 (%)\n", t2.to_string())
    aft = rc[rc["phase"].str.startswith("재해 후")].reset_index(drop=True)
    t2b = share(aft.assign(fam=np.where(aft["famine_word"], "흉년·기근 단어 있음", "없음")), "fam")
    print("   재해 후 기사 중 흉년·기근 단어 유무 (%)\n", t2b.to_string())
    t2c = share(aft.assign(after=aft["after_type"]), "after")
    print("   재해 후: 직전 사건 유형별 (%)\n", t2c.to_string())

    # ③ 1436(세종 18년) 전후, 풀 안
    t3 = share(rc[rc["in_pool"]].assign(period=lambda d: np.where(d["reign"].astype(int) < 18, "1436 이전", "1436 이후")), "period")
    print("\n③ 1436 전후 (풀 안, %)\n", t3.to_string())

    # ④ 기상청 DB 포함 여부 (R 기사 단위와 코드 단위)
    r_art = df[df["article_kind"] == "R"]
    print("\n④ R 예측 기사 중 기상청 DB에 없는 비율: 전체 {:.1%} / 풀 안 {:.1%} / 풀 밖 {:.1%}".format(
        1 - r_art["in_kma_db"].mean(), 1 - r_art.loc[r_art["in_pool"], "in_kma_db"].mean(),
        1 - r_art.loc[~r_art["in_pool"], "in_kma_db"].mean()))
    t4 = pd.crosstab(rc["axis_code"], rc["in_kma_db"].map({True: "DB에 있음", False: "DB에 없음"}), normalize="index").mul(100).round(1)
    t4["코드 수"] = rc["axis_code"].value_counts()
    print("   축별 기상청 DB 포함 (%)\n", t4.to_string())
    t4b = pd.crosstab(rc["code"], rc["in_kma_db"].map({True: "DB에 있음", False: "DB에 없음"}), normalize="index").mul(100).round(1)
    t4b["코드 수"] = rc["code"].value_counts()
    print("   코드별\n", t4b.to_string())

    for label, t in [("①", t1), ("②", t2), ("②-흉년", t2b), ("②-직전유형", t2c), ("③", t3), ("④-축", t4), ("④-코드", t4b)]:
        tables.append(t.reset_index().assign(model=name, table=label))

pd.concat(tables).to_csv(B_DIR / "preview_tables.csv", index=False, encoding="utf-8-sig")
print("\n저장: methods/B_embedding/preview_tables.csv, <모델>/predictions_all_meta.csv")
