# 세종실록 기사 분류 · BERT

팀 공용 학습 기사 600건으로 한국어 사전학습 모델 [KLUE BERT](https://huggingface.co/klue/bert-base)를 파인튜닝한다. 기본 설정에서는 600건 전부로 3 epoch 학습한다. 저장한 모델을 사람 검수 시험 기사 100건에 적용하고 팀의 `scripts/evaluate.py`로 평가한다.

## 입력 파일

| 입력 | 필요한 열 | 사용 단계 |
| --- | --- | --- |
| 팀 공용 `split.csv` | `article_id`, `split` | 전체 |
| 세종실록 `sillok_kda_clean.csv.gz` | `article_id`, `title`, `body_clean` | 전체 |
| `labeling/annotations/llm_draft/train_cli_claude-opus-5-5_few_v0.3_articles.csv` | `article_id`, `article_kind`, `resp_types` | 확인·학습 |
| `labeling/annotations/test_articles.csv` | `article_id`, `article_kind`, `resp_types` | 평가 |

다른 열이 있어도 된다. CSV는 UTF-8로 읽으며 BOM도 허용한다. 대응 코드는 `R1;R5`처럼 기록한다. 같은 코드가 한 기사에서 반복되면 공용 평가 코드와 동일하게 그 코드를 한 번 센다. R 기사에는 대응 코드가 필요하고, O·D·X 기사는 대응 코드 칸을 비운다. 기사 ID와 행 순서는 `split.csv`를 기준으로 맞춘다. 결정 시트는 팀의 제안·결정 분석에 쓰인다.

팀 공통 입력은 `title`과 한자 병기 정제본 `body_clean`을 줄바꿈으로 이어 붙인 텍스트다. 표제가 빈 기사에는 본문을 입력한다. 사건 ID, 사건 유형, 관찰 기간, 기사 날짜는 모델 입력에서 제외하고 `article_id`는 파일을 연결할 때 사용한다. 평가 시에는 학습에 사용한 열 설정을 체크포인트에서 읽는다. 본문 파일은 압축 CSV와 풀어 놓은 CSV를 모두 읽을 수 있다.

## Windows에서 실행

팀 저장소의 `methods/C_bert`에 이 폴더의 파일을 놓고 저장소 맨 위 폴더에서 명령을 실행하는 예시다. 다른 곳에서 실행할 때는 실제 파일 경로를 지정한다.

```powershell
python -m venv .venv-bert
$bertPython = ".\.venv-bert\Scripts\python.exe"
& $bertPython -m pip install -r "methods/C_bert/requirements.txt"
```

학습은 팀이 v0.3 기준으로 판정한 600건을 사용한다. 학습 라벨은 LLM이 생성했고 시험 라벨은 팀원이 직접 판정했다.

```powershell
$trainCsv = "labeling/annotations/llm_draft/train_cli_claude-opus-5-5_few_v0.3_articles.csv"
$testCsv = "labeling/annotations/test_articles.csv"
$splitCsv = "labeling/split.csv"
$corpusCsv = "out/corpus/sillok_kda_clean.csv.gz"
$bertScript = "methods/C_bert/run_bert.py"
$checkpoint = "out/bert/run_01"

& $bertPython $bertScript check --train-labels $trainCsv --test-labels $testCsv --split $splitCsv --corpus $corpusCsv
& $bertPython $bertScript train --train-labels $trainCsv --split $splitCsv --corpus $corpusCsv --checkpoint $checkpoint
```

`check`는 CSV의 중복·누락 ID, 빈 본문, 라벨 값을 확인한다. 첫 학습 때 Hugging Face에서 모델과 토크나이저를 내려받는다. CUDA가 사용 가능하면 GPU를 쓰고, 그 외에는 CPU를 쓴다. GPU 메모리가 부족하면 `--batch-size 2`로 줄일 수 있다. 다시 실행할 때는 새 체크포인트 폴더 이름을 사용한다.

학습 뒤 저장한 체크포인트를 평가한다. `--split`에는 팀 저장소의 `labeling/split.csv`를 지정한다. 같은 저장소 안의 `scripts/evaluate.py`를 찾아 실행한다.

```powershell
& $bertPython $bertScript evaluate --test-labels $testCsv --split $splitCsv --corpus $corpusCsv --checkpoint $checkpoint
```

결과는 기본으로 `methods/C_bert`에 저장된다. 새 평가를 별도로 보관하려면 `--results "out/bert/eval_02"`처럼 경로를 지정한다.

## 결과와 설정

| 파일 | 내용 |
| --- | --- |
| `out/bert/run_01/training.json` | 모델·설정·라벨 분포·epoch별 손실·입력 파일 검증용 해시 |
| `methods/C_bert/predictions_test.csv` | `article_id,article_kind,resp_types` 순서의 기사별 예측 |
| `methods/C_bert/eval_test.json` | R 이진 F1·정확도와 각 95% 부트스트랩 신뢰구간, 키워드·전부 R 기준선, 4분류 참고 점수, 대응 코드 micro F1 |
| `methods/C_bert/errors_test.csv` | 기사 유형이나 대응 코드가 시험 라벨과 다른 기사 ID와 두 라벨 |

공유 BERT에 분류층 두 개를 둔다. 첫 층은 O·D·R·X를 분류하고, 둘째 층은 학습 시 R 기사의 R0~R9 복수 라벨을 학습한다. 기사 유형 손실에는 학습 라벨 빈도의 역제곱근을 가중치로 사용한다. 예측 시 R 기사에만 0.5 기준으로 대응 코드를 붙이고, 기준을 넘는 코드가 없으면 학습에서 본 코드 중 점수가 가장 높은 하나를 붙인다. 팀 공용 평가 코드는 O·D·X를 묶어 R 이진 F1과 정확도를 계산한다. 발표의 비교표에는 `eval_test.json`의 `is_response`와 `resp_types.micro_f1`을 사용한다.

기본 설정은 seed 42, 학습률 2e-5, 배치 4, 최대 384토큰이다. 긴 기사는 토큰 앞부분의 약 3분의 2와 끝부분의 약 3분의 1을 남긴다. 원문 중간의 내용이 잘릴 수 있다. 이 설정은 시험 파일을 사용하기 전에 고정한다. 학습 출처는 팀원이 만든 LLM 라벨이며 시험 라벨은 팀에 의해 검수된다.
