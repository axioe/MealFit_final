# MealFit 식재료 권장 보관 날짜 예측 모델

영수증 품목 원문과 보관 조건을 받아 표준 식재료를 찾고, 기준표에 따른 **권장 보관 날짜** 또는 **다음에 확인할 정보**를 반환하는 규칙 기반 모델입니다. 앞단에 영수증 사진을 읽는 딥러닝 OCR(PaddleOCR)을 선택적으로 붙일 수 있습니다.

- 문서(설계 SDD, 자산 출처, 검증 보고, 인도 문서, 프로젝트 보고서, OCR, 평가 리포트)는 GitHub에 두지 않고 **팀 Google Drive 문서 폴더**에서 관리합니다. 이 저장소에는 코드와 데이터만 있습니다.
- 기준표 버전: `storage-rules-20261202-v2` (표준 59종 = 조건부 날짜 50종 + 안내 9종)

> 권장 보관 날짜는 식재료와 보관 조건을 기준으로 산정한 값입니다. 실제 제품의 소비기한이나 식품의 안전성을 보장하지 않습니다.

## 진행 상황

| 단계 (SDD 12장) | 상태 |
|---|---|
| 1일 차 오전 — 골격, 기준표 반입·검증, 날짜 계산 | 완료 |
| 1일 차 오후 — 정규화, 별칭 매칭, 판정 엔진, CLI, 인수 사례 7건 | 완료 (별칭은 기획 승인 전 draft) |
| 2일 차 오전 — Streamlit 화면, 수동 수정·재계산, 패리티 테스트 | 완료 |
| 2일 차 오후 — 평가 스크립트, 성능표, 인수 재현, 인도 문서 | 완료 (실제 영수증 평가는 자료 대기) |
| 후속 — 영수증 사진 OCR (PaddleOCR) | 완료 (합성 이미지 평가, 실제 사진 미측정) |

## 로컬 실행

Python 3.12 이상.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m pytest
```

설치 없이 테스트만 돌릴 때는 `python -m pytest`만 실행해도 됩니다(`pyproject.toml`이 `src`를 경로에 추가).

### 예측

```powershell
python -m mealfit_expiry predict --text "유정란 10구\n우유 1L" --purchase-date 2026-12-01
python -m mealfit_expiry predict --input receipt.json --output result.json
python -m mealfit_expiry coverage
python -m mealfit_expiry acceptance   # PRD 인수 사례 7건 재현
```

```python
from mealfit_expiry import ItemInput, ReceiptInput, predict_receipt

results = predict_receipt(ReceiptInput(purchase_date="2026-12-01", items=[
    ItemInput("유정란 10구", storage_location="FRIDGE", condition_confirmed=True, storage_started_on_purchase=True),
]))
results[0].date        # '2026-12-22'
results[0].to_dict()   # 원문·자동/적용 표준명·상태·근거·기준표 버전
```

### 시연 화면 (Streamlit)

```powershell
streamlit run app/streamlit_app.py
```

① 영수증 텍스트를 붙여넣고 공통 구매일을 고릅니다(모르면 비워 둠). ② 품목별로 보관 장소·조건 확인·구매 직후 보관 여부·표시 기한·표준명 수정을 고릅니다. 보관 장소를 고르면 그 규칙의 조건을 볼 수 있습니다. ③ '예측하기'를 누르면 결과 표에 **첫 자동 판정**과 **현재 결과**가 나란히 보이고, 표준명을 고친 행에는 '사용자 수정'이 표시됩니다. 입력을 바꾸고 아직 다시 계산하지 않았으면 '직전 결과' 경고가 뜹니다.

화면은 입력만 모으고 판정은 `predict_receipt()`가 합니다. `tests/test_streamlit_parity.py`가 인수 사례 입력을 화면 위젯으로 넣어 두 결과가 같은지 확인합니다.

### 영수증 사진 OCR (선택)

```powershell
pip install -e ".[ocr]"                    # PaddleOCR 3.3.2 + PaddlePaddle 3.2.2 (CPU)
python -m mealfit_expiry ocr-setup         # 모델 3개 받기 (최초 1회, ~/.mealfit/ocr-models)
python -m mealfit_expiry ocr receipt.jpg   # 사진 → 품목 줄 + 구매일 후보
python eval/ocr_eval.py                    # 합성 영수증 이미지로 OCR 평가
```

읽기 전에 문서 방향 분류기(`PP-LCNet_x1_0_doc_ori`, 6.6MB)가 돌아간 사진을 바로 세웁니다. 이전 버전에서 `ocr-setup`을 했다면 한 번 더 실행해 이 모델을 받아야 합니다. 기본 인식 모델은 `korean_PP-OCRv5_mobile_rec`입니다(흐린 사진에서 v3보다 정확, 약 2배 느림). `--rec-model korean_PP-OCRv3_mobile_rec` 또는 환경 변수 `MEALFIT_OCR_REC_MODEL`로 v3를 고를 수 있습니다. 두 모델을 다 받아 두면 `python eval/ocr_eval.py`가 항목별 비교 리포트(`eval/reports/…-compare.md`)까지 만듭니다. 리포트는 실행할 때 생성되며 저장소에는 올리지 않습니다.

#### 실제 영수증 사진 평가

```powershell
python eval/ocr_photo_eval.py --photos 사진폴더 --answers 정답.csv
```

- 사진 파일 이름(확장자 제외)이 정답 CSV의 `영수증ID`와 같아야 합니다(JPEG·PNG). 하위 폴더 이름(예: `밝음/`, `구겨짐/`)은 촬영 조건 묶음으로 쓰여 폴더별 결과표가 따로 생깁니다.
- 정답 CSV는 `eval/templates/real_receipts_template.csv` 형식이고, 사진을 보고 사람이 씁니다.
- 사진이 없는 영수증ID가 있으면 멈추고 목록을 알려 줍니다(`--skip-missing`으로 빼고 진행). 읽지 못한 사진은 품목을 하나도 못 읽은 것으로 채점하고 따로 표시합니다.
- 결과는 `eval/reports/<날짜>-ocr-photo.md`·`.json`에 생기며, 합성 이미지 평가와 같은 채점 함수를 씁니다. 표본이 작으면 95% 구간을 함께 보세요.

화면의 '사진에서 읽기'는 읽은 품목 줄과 구매일을 입력란에 채웁니다. 사용자가 확인·수정한 뒤 예측하며, 판정은 텍스트 입력과 같은 규칙 모델이 합니다. 자세한 내용은 Drive의 OCR 문서에 있습니다.

### 평가·비교

```powershell
python eval/evaluate.py
```

`eval/data/` 아래 JSONL을 모두 읽어 본 모델과 비교 시스템(부분 일치·유사도 식별 변형, 기존 코드 경로)을 채점하고 `eval/reports/`에 리포트를 씁니다. 리포트는 저장소에 올리지 않으며, 결과 해석은 Drive의 EVALUATION 문서에 있습니다. 실제 영수증 정답은 `eval/templates/`의 CSV 양식(작성 방법은 Drive의 templates 문서)으로 받아 `python eval/import_csv.py`로 변환합니다.

### 저수준 API

```python
from datetime import date
from mealfit_expiry import load_rule_table, period_dates

table = load_rule_table()                       # 버전·SHA-256 검증 후 로드
rule = table.by_name("달걀").rule_for("FRIDGE")
period_dates(date(2026, 12, 1), rule.duration_min, rule.duration_max, rule.duration_unit)
# (date(2026, 12, 22), date(2027, 1, 5))
```

---

## MealFit 식재료 재구매 예측

장보기 당일 마감 재고와 개인 사용 이력으로 품목별 소진일과 권장 재구매일을 계산한다. 확인된 사용량 없이 같은 수량의 구매일만 3회 이상 있으면 구매 간격 예상일을 표시한다.

### Streamlit에서 보기

저장소 루트에서 실행한다. Python 3.12에서 검증했다.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

첫 화면에서 달걀·간장·설탕 가상 사례 10건을 볼 수 있다. 사이드바에서 사례를 고르거나 같은 형식의 사용 이력 CSV를 올린다. 구매 직전 잔량을 고치면 날짜가 바뀌며, 전체 결과 CSV에는 현재 입력 파일에 적용한 수정 사항이 반영된다.

같은 화면의 '보관 날짜와 함께 보기'에서 보관 장소·조건을 고르면 보관 모델의 권장 보관 날짜가 소진일 옆에 나란히 나온다. 재료는 표준명이 정확히 같을 때만 연결한다(달걀·간장은 연결, 설탕은 보관 모델에 없어 연결하지 않음). 보관 장소는 기본이 '모름'이며 냉장으로 가정하지 않는다. 소진일이 보관 날짜보다 늦으면 '소진 전에 보관 기간이 지날 수 있음'을 알리고, 권장 재구매일은 바꾸지 않는다. 보관 모델이 날짜를 내지 못하면 그 사유를 그대로 보여 준다. 두 모델은 서로 수정하지 않으며 연결 코드는 `linkage/`에 있다.

### CSV 실행과 검증

예측과 채점은 Python 3.10 이상의 표준 라이브러리로 실행할 수 있다.

```sh
python -m repurchase.cli --input fixtures/mealfit_synthetic_usage_history_v1.csv --output actual_repurchase.csv
python verify_repurchase.py fixtures/mealfit_expected_repurchase_v2.csv actual_repurchase.csv
```

첫 명령은 사례별 예측 한 행을 생성한다. 두 번째 명령은 10개 사례의 PASS/FAIL을 각각 출력한다. 모두 일치하면 마지막 줄은 `PASS: 10/10 cases passed`다. 검증기 종료 코드 1은 사례 또는 값 불일치, 2는 파일·형식 오류다.

입력 파일은 UTF-8 CSV로 저장한다. 한 `case_id` 안에서 사용자·표준 품목·단위를 동일하게 유지하고 마지막 행을 `PREDICT`로 쓴다. 이전 행에는 기준일보다 앞선 `OBSERVED_DAY`, `COMPLETE_CYCLE`, `PURCHASE_ONLY`가 올 수 있다. 빈 수량은 미상이고 0은 확인된 값이다. 10개 사례는 계산 규칙을 검사하는 가상 데이터다. [재구매 모델 SDD](https://docs.google.com/document/d/1FSCfoAio7yG6cKYnJ0-Q4tWVcKri19tnf1KBLLFQ0x8/edit)

### 권장 재구매일과 안전 여유

권장 재구매일 = `예상 소진일 - 미리 장볼 일수 - 안전 여유`이고, 안전 여유는 `내림(소진까지 일수 × 0.4)`일이다. 비교·튜닝 실험(아래)에서 여유 없이 `예상 소진일 - 미리 장볼 일수`로 권장하면 권장일을 따라도 약 3건 중 1건이 그 전에 떨어졌고, 40%를 두면 품목별 5~8%로 줄었다. 예상 소진일은 바뀌지 않는다. 기대값은 `mealfit_expected_repurchase_v2.csv`다.

`--safety-ratio`로 비율을 바꾼다. `0`이면 여유 없이 계산하며 이전 기대값 `mealfit_expected_repurchase_v1.csv`와 일치한다. 화면에서는 사이드바 '안전 여유 (예상 기간 대비 %)'(기본 40)로 같은 값을 바꾼다.

```sh
python -m repurchase.cli --input fixtures/mealfit_synthetic_usage_history_v1.csv --output actual_repurchase_no_buffer.csv --safety-ratio 0
python verify_repurchase.py fixtures/mealfit_expected_repurchase_v1.csv actual_repurchase_no_buffer.csv
```

### 모델 비교·튜닝 실험

실제 소진일을 아는 가상 가구를 시뮬레이션해, 구매일마다 그 이전 기록만으로 예측하고 실제 소진일과 비교한다(백테스트). 개발용 가구로 튜닝·선택하고 따로 만든 평가용 가구로 최종 성능을 잰다. 후보는 현재 규칙(전체 기록 평균), 최근 K일·달력 N일 평균, 지수 가중 평균, Croston-SBA, 중앙값, 구매 간격, 구매 시 잔량 차분, 품목별 보정계수, Gradient Boosting이다. 근거 우선순위, 구매 간격 규칙, 권장일 안전 여유도 같은 방식으로 튜닝한다.

```sh
python -m pip install -r experiments/repurchase/requirements.txt
python -m experiments.repurchase.run            # 약 2분, 결과는 experiments/repurchase/reports/
python -m experiments.repurchase.run --quick    # 가구 수를 줄인 빠른 확인
```

`reports/`에 실험별 CSV, 그림 4개, `summary.md`, 선택값과 실행 환경(`decision.json`)이 생긴다. 저장소에는 올리지 않으며 결과 해석은 Drive의 재구매 모델 비교·튜닝 실험 보고서에 있다. `tests/test_repurchase_experiment_parity.py`는 실험이 채점한 계산이 `repurchase.model.predict`와 같은지 확인한다.
