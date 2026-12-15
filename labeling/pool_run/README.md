# 재해 풀 15,402건 LLM 판정 나눠 돌리기

방법 D 시험(F1 0.940)과 같은 조건으로 풀 전체 기사를 판정합니다. 세 사람이 남은 기사를 나눠 돌립니다.

- 조건: `claude-opus-5-5`, few-shot, 프롬프트 v0.3, 입력은 표제와 본문(`body_clean`)만. 사건 정보, 날짜, 기사 ID는 넣지 않습니다.
- `system.txt`는 `methods/D_llm/runs/test_cli_claude-opus-5-5_few_v0.3.system.txt`와 같은 파일입니다. 고치지 마세요.
- 이미 판정한 기사와 few-shot 예시 7건은 목록에서 뺐습니다. 예시 7건은 따로 표시합니다.

| 파일 | 담당 |
| --- | --- |
| `chunk_A.csv` | 윤다은 |
| `chunk_B.csv` | (팀원 1) |
| `chunk_C.csv` | (팀원 2) |

## 돌리는 법

1. Claude Code가 설치되어 있고 로그인되어 있어야 합니다. 판정은 본인 Claude 요금제 사용량으로 나갑니다(약 4,800건, 35~40달러어치).
2. 저장소 맨 위 폴더에서 실행합니다.

```bash
git fetch origin
git switch llm/pool-labeling
python3 labeling/pool_run/share_run.py labeling/pool_run/chunk_B.csv
```

- 중간에 끊기거나 오류가 나면 같은 명령을 다시 실행하세요. 끝난 기사는 건너뛰고, 오류 난 기사만 다시 판정합니다.
- 동시 호출은 기본 8개입니다. `--workers 12`처럼 바꿀 수 있지만, 계정 속도 제한 때문에 크게 빨라지지는 않습니다.
- 끝나면 `labeling/pool_run/chunk_B.jsonl`이 생깁니다. 이 파일을 카톡으로 보내 주세요. 합치기와 검증(시험 100건 재현 확인)은 윤다은이 합니다.

결과를 본 뒤 프롬프트나 설정을 바꾸지 마세요. 바꾸면 시험 점수와의 연결이 끊깁니다.
