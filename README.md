# MealFit 식재료 재구매 예측

장보기 당일 마감 재고와 개인 사용 이력으로 품목별 소진일과 권장 재구매일을 계산한다. 확인된 사용량 없이 같은 수량의 구매일만 3회 이상 있으면 구매 간격 예상일을 표시한다.

## Streamlit에서 보기

저장소 루트에서 실행한다. Python 3.12에서 검증했다.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

첫 화면에서 달걀·간장·설탕 가상 사례 10건을 볼 수 있다. 사이드바에서 사례를 고르거나 같은 형식의 사용 이력 CSV를 올린다. 구매 직전 잔량을 고치면 날짜가 바뀌며, 전체 결과 CSV에는 현재 입력 파일에 적용한 수정 사항이 반영된다.

## CSV 실행과 검증

예측과 채점은 Python 3.10 이상의 표준 라이브러리로 실행할 수 있다.

```sh
python -m repurchase.cli --input fixtures/mealfit_synthetic_usage_history_v1.csv --output actual_repurchase.csv
python verify_repurchase.py fixtures/mealfit_expected_repurchase_v1.csv actual_repurchase.csv
```

첫 명령은 사례별 예측 한 행을 생성한다. 두 번째 명령은 10개 사례의 PASS/FAIL을 각각 출력한다. 모두 일치하면 마지막 줄은 `PASS: 10/10 cases passed`다. 검증기 종료 코드 1은 사례 또는 값 불일치, 2는 파일·형식 오류다.

입력 파일은 UTF-8 CSV로 저장한다. 한 `case_id` 안에서 사용자·표준 품목·단위를 동일하게 유지하고 마지막 행을 `PREDICT`로 쓴다. 이전 행에는 기준일보다 앞선 `OBSERVED_DAY`, `COMPLETE_CYCLE`, `PURCHASE_ONLY`가 올 수 있다. 빈 수량은 미상이고 0은 확인된 값이다. 10개 사례는 계산 규칙을 검사하는 가상 데이터다. [재구매 모델 SDD](https://docs.google.com/document/d/1FSCfoAio7yG6cKYnJ0-Q4tWVcKri19tnf1KBLLFQ0x8/edit)
