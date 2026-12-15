"""B4. 세종실록 전체(30,883건)에 B 모델 적용 (교차 확인용, 풀 밖 표본 H층용)

- 분류기는 B2에서 시험 전에 고정한 설정(C, 코드 설정)으로 학습 600건에 다시 맞춘다. 새 설정을 고르지 않는다.
- 먼저 시험 100건 예측이 B2에서 저장한 predictions_test.csv와 똑같은지 확인하고, 같을 때만 전체를 예측한다.
- 출력: <모델>/predictions_all.csv  (한 행 = 기사 1건)
- 기상청·사건·규칙 열은 판정 뒤에 붙이는 분석용 정보다. 모델 입력에는 쓰지 않는다.

실행: methods/B_embedding 폴더에서  python B4_predict_all.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import Doc2Vec, FastText, Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 20261205
np.random.seed(SEED)
B_DIR = Path(__file__).resolve().parent
ROOT = B_DIR.parent.parent
CACHE = B_DIR / "cache"
sys.path.insert(0, str(ROOT / "scripts"))
from rules import COMMON_LINK, LINK_RULES, response_hits  # noqa: E402

CODES = ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R0"]
HEAVEN = {"R1", "R2", "R3", "R4"}  # 의례, 근신, 구언, 형벌 완화
PEOPLE = {"R5", "R6", "R7", "R9"}  # 구제, 부담 경감, 조사·파견, 금령

# ---------- 데이터 ----------
split = pd.read_csv(ROOT / "labeling" / "split.csv", encoding="utf-8-sig")
labels = pd.read_csv(ROOT / "labeling" / "annotations" / "llm_draft" / "train_cli_claude-opus-5-5_few_v0.3_articles.csv",
                     encoding="utf-8-sig")
tokens = pd.read_pickle(CACHE / "tokens.pkl").set_index("article_id")["tokens"]
train = split[split["split"] == "train"].merge(labels[["article_id", "article_kind", "resp_types"]], on="article_id")
test_ids = split.loc[split["split"] == "test", "article_id"].tolist()
assert len(train) == 600 and len(test_ids) == 100

models = {"w2v": Word2Vec.load(str(CACHE / "w2v.model")),
          "ft": FastText.load(str(CACHE / "ft.model")),
          "d2v": Doc2Vec.load(str(CACHE / "d2v.model"))}


def mean_vector(kv, toks, use_oov):
    words = toks if use_oov else [w for w in toks if w in kv]
    if not words:
        return np.zeros(kv.vector_size)
    return np.mean([kv[w] for w in words], axis=0)


def doc_vectors(name, ids):
    m = models[name]
    if name == "d2v":
        out = []
        for aid in ids:
            m.random.seed(SEED)
            out.append(m.infer_vector(tokens[aid], epochs=m.epochs))
        return np.vstack(out)
    return np.vstack([mean_vector(m.wv, tokens[aid], use_oov=(name == "ft")) for aid in ids])


def make_clf():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000, random_state=SEED))


def make_code_clf(C, cw):
    return OneVsRestClassifier(make_pipeline(
        StandardScaler(), LogisticRegression(C=C, class_weight=cw, max_iter=5000, random_state=SEED)))


def code_matrix(series):
    sets = [set(str(v).split(";")) if isinstance(v, str) else set() for v in series]
    return np.array([[int(c in s) for c in CODES] for s in sets])


def codes_from_proba(P, force_one):
    Y = (P >= 0.5).astype(int)
    if force_one:
        empty = Y.sum(axis=1) == 0
        Y[empty, P[empty].argmax(axis=1)] = 1
    return Y


def axis_of(codes):
    s = set(codes.split(";")) if codes else set()
    h, p = bool(s & HEAVEN), bool(s & PEOPLE)
    return "둘 다" if h and p else "하늘" if h else "백성" if p else ("기타" if s else "")


# ---------- B2와 같은 학습 ----------
y_train = (train["article_kind"] == "R").to_numpy()
Y_codes = code_matrix(train.loc[y_train, "resp_types"])

# B2에서 시험 전에 고정한 설정을 그대로 쓴다(B2 3장·5장 출력, README 표).
# 격자를 다시 돌리면 Doc2Vec infer_vector의 미세한 차이로 동점 근처 설정이 바뀔 수 있어 고정값을 쓴다.
FIXED = {"w2v": {"C_r": 0.01, "C": 0.1, "cw": None, "force": True},
         "ft": {"C_r": 0.1, "C": 0.1, "cw": None, "force": True},
         "d2v": {"C_r": 0.001, "C": 0.001, "cw": "balanced", "force": True}}

fitted = {}
for name in models:
    X = doc_vectors(name, train["article_id"])
    f = FIXED[name]
    clf_r = make_clf().set_params(logisticregression__C=f["C_r"]).fit(X, y_train)
    cb = {"force": f["force"], "model": make_code_clf(f["C"], f["cw"]).fit(X[y_train], Y_codes)}
    fitted[name] = (clf_r, cb)
    print(f"{name}: 고정 설정 {f}")


def predict(name, ids):
    clf_r, cb = fitted[name]
    X = doc_vectors(name, ids)
    p_r = clf_r.predict_proba(X)[:, 1]
    is_r = clf_r.predict(X).astype(bool)
    code_p = cb["model"].predict_proba(X)
    code_y = codes_from_proba(code_p, cb["force"])
    codes = [";".join(c for c, v in zip(CODES, row) if v) if r else "" for r, row in zip(is_r, code_y)]
    out = pd.DataFrame({"article_id": list(ids), "article_kind": np.where(is_r, "R", "X"), "resp_types": codes,
                        "p_R": p_r.round(4)})
    for c, p in zip(CODES, code_p.T):
        out[f"p_{c}"] = p.round(4)
    return out


# ---------- 재현 확인: 시험 100건이 B2 저장본과 같은가 ----------
for name in models:
    saved = pd.read_csv(B_DIR / name / "predictions_test.csv", keep_default_na=False)
    now = predict(name, test_ids)[["article_id", "article_kind", "resp_types"]]
    same = saved.set_index("article_id").loc[now["article_id"]].reset_index().equals(now)
    print(f"{name}: 시험 100건 예측이 저장본과 같은가 → {same}")
    if not same:
        sys.exit("재현 실패: 전체 예측을 하지 않습니다.")

# ---------- 분석용 정보 (판정 뒤에 붙임) ----------
corpus = pd.read_csv(ROOT / "out" / "corpus" / "sillok_kda_clean.csv.gz")
text = corpus["title"].fillna("") + " " + corpus["body"].fillna("")
all_link = sum(LINK_RULES.values(), []) + COMMON_LINK
meta = corpus[["article_id", "reign", "leap", "month", "day", "seq", "title"]].copy()
meta["rule_resp_any"] = [";".join(response_hits(t)) for t in text]
meta["rule_hit_any"] = (meta["rule_resp_any"] != "") & np.array([any(w in t for w in all_link) for t in text])

pool = pd.read_csv(ROOT / "out" / "sejong_pool.csv")
pool_meta = pool.groupby("article_id").agg(
    types=("type", lambda s: ";".join(sorted(set(s)))),
    episode_ids=("episode_id", lambda s: ";".join(s)),
    in_kma_episode=("in_kma_episode", "any"),
    rule_hit_pool=("rule_hit", "any")).reset_index()
meta = meta.merge(pool_meta, on="article_id", how="left")
meta["in_pool"] = meta["types"].notna()
meta["in_kma_episode"] = meta["in_kma_episode"].fillna(False).astype(bool)
meta = meta.merge(split[["article_id", "split"]].rename(columns={"split": "used_in"}), on="article_id", how="left")
meta["used_in"] = meta["used_in"].fillna("")

# ---------- 전체 예측 ----------
ids = corpus["article_id"].tolist()
for name in models:
    pred = predict(name, ids)
    pred["axis"] = pred["resp_types"].map(axis_of)
    out = meta.merge(pred, on="article_id")
    cols = ["article_id", "reign", "leap", "month", "day", "seq", "title", "in_pool", "types", "episode_ids",
            "article_kind", "resp_types", "axis", "p_R", "in_kma_episode", "rule_hit_pool", "rule_hit_any",
            "rule_resp_any", "used_in"] + [f"p_{c}" for c in CODES]
    out[cols].to_csv(B_DIR / name / "predictions_all.csv", index=False, encoding="utf-8-sig")
    r = out[out["article_kind"] == "R"]
    print(f"\n[{name}] 저장: {name}/predictions_all.csv  R 예측 {len(r):,}건 "
          f"(풀 안 {int(r['in_pool'].sum()):,} / 풀 밖 {int((~r['in_pool']).sum()):,})")
