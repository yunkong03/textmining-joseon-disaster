# D. LLM 분류

- 담당: (이름)
- 입력 열: `title` + `body_clean` (A·B·C와 같은 입력. 사건 정보, 날짜, 기사 ID는 넣지 않는다)
- 토큰화: 없음 (모델에 원문을 그대로 넣는다)
- 프롬프트: `labeling/llm_prompt.md`의 시스템 프롬프트와 출력 형식 + 지침 예시 A, B, C, E, F, G, H (`labeling/fewshot_examples.json`)
  - 실제로 들어간 시스템 프롬프트 전문은 실행할 때마다 `runs/<실행이름>.system.txt`에 저장된다.
  - 기사 하나를 판정할 때마다 새로 호출한다. 이전 기사나 다른 대화 내용은 보지 않는다.
- 학습 데이터: 쓰지 않는다 (예시 몇 개만 프롬프트에 넣는다). 시험 기사는 예시로 쓰지 않는다.

## 실행
```
# 시험 100건 (보고서에 쓰는 D 결과). BAZE 게이트웨이, 키는 각자 ~/.bashrc의 BAZE_API_KEY
pip install anthropic
python3 scripts/llm_label.py run --split test --backend baze --shots few --model claude-opus-5-5
python3 scripts/llm_label.py export methods/D_llm/runs/test_baze_claude-opus-5-5_few_v0.3.jsonl
python3 scripts/evaluate.py methods/D_llm
```
- `--shots zero`로 바꾸면 예시 없이 지시문만 넣는다. 두 조건을 비교하면 예시의 효과를 볼 수 있다.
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
- kind macroF1 / resp macroF1: (시험 정답 판정 후 채움)

## 오류 분석 메모
- (채움)
