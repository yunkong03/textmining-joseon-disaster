# 방법별 작업 폴더 (A~D)

4명이 **같은 입력, 같은 시험 세트, 같은 평가 코드**로 비교하기 위한 폴더다.

| 폴더 | 방법 | 담당 |
|---|---|---|
| `A_tfidf/` | TF-IDF + 로지스틱회귀/SVM, 키워드 규칙 | (미정) |
| `B_embedding/` | FastText/Word2Vec(세종실록으로 학습), Doc2Vec | (미정) |
| `C_bert/` | BERT / Sentence-BERT 파인튜닝 | (미정) |
| `D_llm/` | LLM 분류(예시 몇 개) | 윤다은 |

## 공통 입력
- 본문: `out/corpus/sillok_kda_clean.csv.gz`
  - `body_clean`: 각주 번호와 한자 병기를 지우고 조사 앞 띄어쓰기를 고친 본문. **A~D 모두 `title` + `body_clean`을 쓴다.**
  - `body`: 원본(한자 병기 포함). 모델 입력으로 쓰지 않는다. 사건 정보와 날짜도 입력에 넣지 않는다.
  - `hanja_terms`: `감선:減膳;사면:赦免` 형식. 한자 정보라서 모델 입력으로 쓰지 않는다.
- 판정 후보: `out/sejong_pool.csv` (사건 기간 기사 목록)
- 데이터 분할: `labeling/split.csv` (train/test). **test 기사는 학습, 튜닝, 프롬프트 예시에 절대 쓰지 않는다.**
- 학습 라벨(600건): `labeling/annotations/llm_draft/train_cli_claude-opus-5-5_few_v0.3_articles.csv` (LLM이 붙인 라벨. `article_kind`가 R이면 1, 나머지는 0으로 쓴다)
- 시험 정답(100건): `labeling/annotations/test_articles.csv` (사람 판정. 채점에만 쓴다)

## 공통 출력 (각 폴더에 둔다)
```
methods/<폴더>/
├── README.md               방법 설명, 토큰화, 하이퍼파라미터, 실행 방법 (아래 템플릿)
├── *.py 또는 *.ipynb       코드
└── predictions_test.csv    article_id, article_kind, resp_types
```
- `article_kind`: 대응이면 R, 아니면 X
- `resp_types`: 대응 유형. 비워도 된다 (열 이름은 있어야 한다)

## 평가 (모두 같은 명령)
```
python3 scripts/evaluate.py methods/A_tfidf
```
- 결과: `eval_test.json`(점수), `errors_test.csv`(R인지 아닌지를 틀린 기사 목록)
- **주 지표: R인지 아닌지(R vs O·D·X) 이진 F1과 정확도.** 라벨은 O/D/R/X 그대로 두고 채점할 때만 묶는다. 시험 정답에 O와 D가 1건씩뿐이라 4분류 macro F1은 참고용으로만 남긴다.
- 대응 유형 F1도 출력되지만 `resp_types`를 비워 낸 방법은 무시한다.
- 기준선: "전부 R"과 키워드 규칙(`split.csv`의 `rule_hit`) 점수가 같이 나온다. 규칙 점수를 넘는지 확인한다.
- 신뢰구간: R 이진 F1과 정확도 옆 `[하한-상한]`은 95% 부트스트랩 신뢰구간이다(`eval_test.json`의 `f1_ci95`, `accuracy_ci95`). 시험이 100건이라 구간이 겹치는 차이는 "비슷하다"로 해석한다.
- 발표용 비교표는 각 폴더의 `eval_test.json`을 모아서 만든다.

## 각 폴더 README 템플릿
```
# <방법 이름>
- 담당:
- 입력 열: body_clean / body
- 토큰화: (예: Mecab 명사+동사 어간, 사용자 사전 resources/user_dict.csv)
- 모델과 하이퍼파라미터:
- 학습 데이터: train N건 (교차검증 방식)
- 실행: python3 methods/<폴더>/run.py
- 결과: R 이진 F1, 정확도 (evaluate.py 출력 그대로)
- 오류 분석 메모: 자주 틀린 유형, 이유
```
