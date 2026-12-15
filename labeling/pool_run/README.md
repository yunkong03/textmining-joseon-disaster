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

1. Claude Code가 설치되어 있고 로그인되어 있어야 합니다. 판정은 본인 Claude 요금제 사용량으로 나갑니다(약 4,830건, 건당 약 0.013달러로 약 65달러어치).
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

## 최종 결과 형식 (합친 뒤, 윤다은이 만듦)

판정 자체(LLM 출력 JSON)는 시험 때와 같게 둡니다. 출력 형식에 맞추는 일은 합친 뒤 변환 단계에서 합니다. 형식은 B의 `methods/B_embedding/*/predictions_all.csv`(브랜치 `analysis/full-corpus-b-rule`)와 같습니다.

`methods/D_llm/pool/predictions_pool.csv`: 한 행 = 풀 기사 1건(15,402행)

| 열 | 값 |
| --- | --- |
| `article_id`, `reign`, `leap`, `month`, `day`, `seq`, `title`, `in_pool`, `types`, `episode_ids` | B 파일과 같은 메타 열 |
| `article_kind` | D 판정 O/D/R/X |
| `resp_types` | D 대응 코드, `;`로 연결 (R이 아니면 빈칸) |
| `axis` | B4의 `axis_of`와 같은 규칙: 하늘 / 백성 / 둘 다 / 기타 |
| `p_R`, `p_R1`~`p_R0` | 빈칸 (LLM은 확률을 내지 않음) |
| `in_kma_episode`, `rule_hit_pool`, `rule_hit_any`, `rule_resp_any`, `used_in` | B 파일과 같은 분석용 열 |
| `fewshot` | few-shot 예시 기사면 True (정답을 보고 푼 셈이라 분석에서 표시) |

- `methods/D_llm/pool/decisions_pool.csv`: 한 행 = 요구 1건 (기존 학습 라벨 decisions와 같은 열)
- `methods/D_llm/pool/run_log.md`: 날짜, 계정별 담당 몫, 오류 수, 재시도 수, 걸린 시간, 시험 100건 재현 결과
- 풀 밖 표본은 `outside_sample.csv`(article_id, 층, 가중치)를 받으면 같은 조건으로 돌려 같은 형식(`predictions_outside.csv`)으로 냅니다.

## 합치는 단계에서 하는 일 (윤다은)

1. **형식 검사:** `share_run.py`는 `article_kind`만 확인합니다. 합칠 때 저장된 원래 응답(`raw`)을 `scripts/llm_label.py`의 `parse_output`으로 모두 다시 검사합니다(대응 코드 R0~R9, 결정 값, 기사 ID). 걸린 기사만 같은 조건으로 다시 판정합니다. 스크립트를 바꾸면 실행 방법이 바뀌므로 이 단계에서 처리합니다.
2. **few-shot 예시 7건:** 같은 조건으로 따로 판정했고(12/15), 최종 파일에 `fewshot = True`로 표시합니다.
3. **중복 정리:** 다시 실행하면 오류 난 기사의 새 결과가 파일 끝에 붙습니다. 기사마다 오류 없는 마지막 결과 1행만 남깁니다.
4. **조건 확인:** 시험 100건의 판정이 `methods/D_llm/predictions_test.csv`와 (거의) 같은지 비교해 `run_log.md`에 적습니다.
