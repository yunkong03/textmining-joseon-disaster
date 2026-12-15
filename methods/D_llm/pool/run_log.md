# 세종대 재해 풀 판정 병합 기록

작성: 2026-12-15 (Asia/Seoul). 이 단계에서는 새 LLM 호출 없이 저장된 결과를 병합·검사했다.

## 범위와 출처

- `out/sejong_pool.csv`의 고유 기사 **15,402건**을 모두 포함한다. A 4,831건, B 4,831건, C 4,829건, 선행 풀 판정 904건, few-shot 예시 7건이다. 출처 사이 겹침과 누락은 없다.
- 기사별로 오류 없는 마지막 JSONL 행을 선택했다. 모든 선택 행의 원래 `raw`를 `scripts/llm_label.py`의 `parse_output`으로 다시 검사했고, 저장된 `label`과 같은지도 확인했다. 15,402건 모두 통과했다.
- `labeling/pool_run/system.txt`, 선행 풀 실행 프롬프트, 시험 100건 실행 프롬프트의 SHA-256은 모두 `b29d79edab7b7747d1020cc6bb09a44c315e91599906693977d2131108f0ea7f`로 같다. 다만 아래 Codex 판정에는 이 동일 프롬프트·모델 조건을 입증할 수 없다.
- 원본 JSONL은 변경하지 않았다. 병합본은 `combined_pool.jsonl`; 원본 파일의 전체 SHA-256은 `merge_summary.json`에 기록했다.

| 출처 | 성공 기사 | 저장된 행 | 오류 행 | 기록된 시각 범위 | 모델 |
| --- | ---: | ---: | ---: | --- | --- |
| 선행 풀 | 904 | 906 | 2 | 18:06:06–18:29:12 | Claude Opus 5.5 |
| few-shot 별도 판정 | 7 | 7 | 0 | 18:45:11–18:45:17 | Claude Opus 5.5 |
| A | 4,831 | 4,923 | 92 | 18:32:17–19:32:00 | Claude Opus 5.5 |
| B 원본 | 4,726 | 7,715 | 2,989 | 19:02:13–21:17:05 | Claude Opus 5.5 |
| B 보충 | 105 | 105 | 0 | 21:29:41 | Codex |
| C 합본 | 4,829 | 4,829 | 0 | 19:02:55–20:21:29 | Claude 2,511 / Codex 2,318 |

시각 범위는 결과 파일의 첫·마지막 타임스탬프이며 실제 연속 실행 시간과 같다고 단정할 수 없다. A와 B의 오류 행은 재시도 이력을 포함한다. C는 전달받은 합본에 성공 행만 있으므로 이전 오류나 재시도 횟수를 알 수 없다. 계정 식별 정보도 결과 파일에는 없다. 기록된 `cost_usd`의 합은 약 **$163.22**이지만 CLI의 추정 사용액이며 Codex 판정 비용과 C의 일부 재사용 행 비용은 포함되지 않는다.

## 판정 조건과 검토 사항

최종 15,402건 중 **Claude Opus 5.5가 12,979건, Codex가 2,423건**이다(B 보충 105건과 C 2,318건). 따라서 이 합본은 원래의 Claude 단일 모델 방법 D 결과로 제시할 수 없다. `predictions_pool.csv`와 `articles.csv`의 `model`, `source`, `fewshot` 열에서 구분할 수 있다. few-shot 7건은 입력 예시로 사용한 기사이므로 독립적인 새 예측으로 해석하지 않는다.

`quality_issues.csv`에 다음을 기록했다.

- C의 Codex 비-R 기사 78건에서 `link_basis=??`를 내보내는 `articles.csv`에서만 `없음`으로 정규화했다.
- C의 Codex R 기사 `kda_12109022_001`에서 `link_basis=??`를, 본문의 “결실이 안 된 고을”을 근거로 `명시`로 정규화했다.
- C의 R 기사 3건(`kda_12705008_001`, `kda_13106020_001`, `kda_11712017_004`)은 원본에 `decisions=[]`다. 근거 없는 결정 항목을 만들어 넣지 않았으며 검토 대상으로 남겼다.

## 시험 100건 재현 확인

기준은 기존 `methods/D_llm/predictions_test.csv`의 복사본 `reproduction_baseline.csv`다. 100건 모두 풀 병합본에 있다. `test_reproduction.csv`에 기사별 기존·새 판정과 모델 출처를 적었다. 대응 코드 순서가 달라도 같은 집합이면 일치로 보았다.

| 비교 범위 | 기사 수 | 기사 종류 일치 | 대응 코드 집합 일치 | 둘 다 일치 |
| --- | ---: | ---: | ---: | ---: |
| 전체 | 100 | 95 | 87 | 87 |
| Claude 판정 | 74 | 72 | 67 | 67 |
| Codex 판정 | 26 | 23 | 20 | 20 |

코드 문자열까지 순서대로 같은 것은 86건이다. `scripts/evaluate.py`로 같은 시험 정답에 대해 다시 채점한 R 대 나머지 F1은 **0.932**이며, 원래 저장된 방법 D 결과는 **0.940**이다. 이 수치는 판정 일치율과 구별해야 하며, 섞인 모델의 재채점 결과를 Claude 단일 모델의 재현 점수로 해석할 수 없다. 재채점 세부 결과는 `reproduction_test/eval_test.json`에 있다.

## 출력 파일

- `predictions_pool.csv`: 풀 기사 15,402행. B의 `predictions_all.csv` 메타데이터 열 14개를 같은 방식으로 만들고, 실제 B 파일의 해당 15,402행과 전부 대조해 불일치가 없음을 확인했다. 확률 열은 빈칸이다.
- `articles.csv`: 기사 15,402행, 학습 라벨 기사 템플릿의 판정·근거 열과 모델 출처.
- `decisions.csv` 및 `decisions_pool.csv`: 동일한 결정 2,026행. 원본에 없는 `implemented`는 빈칸이다.
- `combined_pool.jsonl`: 선택된 원본 성공 응답 한 행씩 15,402행. 원본 라벨은 정규화하지 않았다.
- `test_reproduction.csv`, `predictions_test_recheck.csv`, `reproduction_test/`: 시험 비교와 재채점.
- `merge_summary.json`, `quality_issues.csv`: 입력 파일 해시·집계와 정규화·검토 항목.

재생성 명령: 저장소 루트에서 `python3 scripts/18_merge_pool.py`. 입력 JSONL은 `labeling/pool_run/`에 있으며 원본 데이터라 Git 추적에서 제외된다.
