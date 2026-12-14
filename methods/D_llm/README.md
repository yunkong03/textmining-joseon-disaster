# D. LLM 분류

- 담당: 윤다은
- 입력 열: `title` + `body_clean` (A·B·C와 같은 입력. 사건 정보, 날짜, 기사 ID는 넣지 않는다)
- 토큰화: 없음 (모델에 원문을 그대로 넣는다)
- 프롬프트: `labeling/llm_prompt.md`의 시스템 프롬프트와 출력 형식 + 지침 예시 A, B, C, E, F, G, H (`labeling/fewshot_examples.json`)
  - 실제로 들어간 시스템 프롬프트 전문은 실행할 때마다 `runs/<실행이름>.system.txt`에 저장된다.
  - 기사 하나를 판정할 때마다 새로 호출한다. 이전 기사나 다른 대화 내용은 보지 않는다.
- 학습 데이터: 쓰지 않는다 (예시 몇 개만 프롬프트에 넣는다). 시험 기사는 예시로 쓰지 않는다.

## 실행
```
# 시험 100건 (보고서에 쓰는 D 결과). Claude Code 요금제로 실행
python3 scripts/llm_label.py run --split test --backend cli --shots few --model claude-opus-5-5
python3 scripts/llm_label.py export methods/D_llm/runs/test_cli_claude-opus-5-5_few_v0.3.jsonl
python3 scripts/evaluate.py methods/D_llm
```
- `--shots zero`로 바꾸면 예시 없이 지시문만 넣는다 (아직 돌리지 않았다).
- 중간에 끊겨도 다시 실행하면 끝난 기사는 건너뛴다. 형식이 틀린 답은 `error`로 기록하고 다음 실행 때 다시 시도한다.

## 학습 600건 라벨 (A·B·C용)
입력은 사건 정보 + 날짜 + `title` + `body`(원본)다. 사건 정보는 "사건과 다른 이유"를 memo에 표시하는 데만 쓴다.
지침 v0.2로 만든 이전 초안은 `labeling/archive/llm_draft_v0.2/`에 있다. 쓰지 않는다.
```
python3 scripts/llm_label.py run --split train --backend cli --shots few
python3 scripts/llm_label.py export labeling/annotations/llm_draft/train_cli_claude-opus-5-5_few_v0.3.jsonl
```
- `--backend cli`는 Claude Code의 `claude -p`로 돌린다 (사용자 요금제 안에서 실행).
- 결과 `*_articles.csv`, `*_decisions.csv`를 학습 라벨로 쓴다. 사람이 전수 검수하지 않은 LLM 생성 라벨이다.

## 결과
2026-12-14, Claude Opus 5.5, few-shot, 1회 실행. 100건 모두 형식 오류 없이 답했다.

| | F1 [95% 신뢰구간] | 정밀도 | 재현율 | 정확도 |
|---|---|---|---|---|
| **D (LLM)** | **0.940** [0.886-0.981] | 0.979 | 0.904 | 0.940 |
| 키워드 규칙 | 0.911 [0.852-0.960] | 0.850 | 0.981 | 0.900 |
| 전부 R | 0.684 [0.592-0.765] | 0.520 | 1.000 | 0.520 |

- 키워드 규칙과의 차이는 유의하지 않다. D만 맞힌 기사 9건, 규칙만 맞힌 기사 5건이고 McNemar p=0.42다.
- 시험 100건에는 규칙이 잡는 기사가 60건이다. 후보 풀에서는 2.9%뿐이라 시험이 규칙에 유리하다.
- 학습 600건 라벨도 같은 모델이 붙였다. 그래서 A~C는 이 모델의 판단을 배운 셈이다. 시험 정답은 사람이 판정했다.
- `predictions_test.csv`의 `resp_types`는 참고용이다.

## 오류 분석 메모
틀린 기사는 6건이다 (`errors_test.csv`). 대부분 재해가 조치의 이유인지 배경인지 애매한 기사다.

| 기사 | 정답 | D | 내용 |
|---|---|---|---|
| `kda_11509013_001` | R | X | 흉년에 백성을 부역시키기 어렵다고 했으나 축성을 계속하기로 함 |
| `kda_11712017_001` | R | X | 흉년의 손실 조사를 너무 가볍게 한 관리의 처벌 논의 |
| `kda_12207001_003` | R | X | 빗물이 넘쳐 군사를 일으키기 어렵다며 토벌을 미루자고 함 |
| `kda_12306013_001` | R | X | 의창 곡식을 반만 거두는 안. 흉년은 미납의 배경으로 나옴 |
| `kda_12610020_002` | R | X | 일식, 월식 때 형벌 보고를 금하는 상시 규정 |
| `kda_12010016_002` | X | R | 거듭된 흉년 등을 이유로 군용 경차관 파견을 미루자고 함 |
