# D. LLM 분류

- 담당: (이름)
- 입력 열: `body` (원본. 한자 병기가 사면 赦免/辭免 같은 동음이의어 구분에 도움이 된다)
- 토큰화: 없음 (모델에 원문을 그대로 넣는다)
- 프롬프트: `labeling/llm_prompt.md`의 시스템 프롬프트와 출력 형식 + 지침 예시 A, B, C, E, G, H (`labeling/fewshot_examples.json`)
  - 실제로 들어간 시스템 프롬프트 전문은 실행할 때마다 `runs/<실행이름>.system.txt`에 저장된다.
  - 기사 하나를 판정할 때마다 새로 호출한다. 이전 기사나 다른 대화 내용은 보지 않는다.
- 학습 데이터: 쓰지 않는다 (예시 몇 개만 프롬프트에 넣는다). 시험 기사는 예시로 쓰지 않는다.

## 실행
```
# 시험 100건 (보고서에 쓰는 D 결과). BAZE 게이트웨이, 키는 각자 ~/.bashrc의 BAZE_API_KEY
pip install anthropic
python3 scripts/llm_label.py run --split test --backend baze --shots few --model claude-opus-5-5
python3 scripts/llm_label.py export methods/D_llm/runs/test_baze_claude-opus-5-5_few.jsonl
python3 scripts/evaluate.py methods/D_llm
```
- `--shots zero`로 바꾸면 예시 없이 지시문만 넣는다. 두 조건을 비교하면 예시의 효과를 볼 수 있다.
- 중간에 끊겨도 다시 실행하면 끝난 기사는 건너뛴다. 형식이 틀린 답은 `error`로 기록하고 다음 실행 때 다시 시도한다.

## 학습 300건 초안 (A·B·C용)
```
python3 scripts/llm_label.py run --split train --backend cli --shots few
python3 scripts/llm_label.py export labeling/annotations/llm_draft/train_cli_claude-opus-5-5_few.jsonl
```
- `--backend cli`는 Claude Code의 `claude -p`로 돌린다 (사용자 요금제 안에서 실행).
- 결과 `*_articles.csv`, `*_decisions.csv`는 초안이다. 사람이 검수해서 `labeling/annotations/train_articles.csv`, `train_decisions.csv`로 확정한다.

## 결과
- kind macroF1 / resp macroF1: (시험 정답 판정 후 채움)

## 오류 분석 메모
- (채움)
