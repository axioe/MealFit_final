# MealFit 식재료 권장 보관 날짜 예측 모델

영수증 품목 원문과 보관 조건을 받아 표준 식재료를 찾고, 기준표에 따른 **권장 보관 날짜** 또는 **다음에 확인할 정보**를 반환하는 규칙 기반 모델입니다.

- 설계: [docs/SDD.md](docs/SDD.md)
- 재사용 자산 출처: [docs/ASSETS.md](docs/ASSETS.md)
- 기준표 버전: `storage-rules-20261202-v2` (표준 59종 = 조건부 날짜 50종 + 안내 9종)

> 권장 보관 날짜는 식재료와 보관 조건을 기준으로 산정한 값입니다. 실제 제품의 소비기한이나 식품의 안전성을 보장하지 않습니다.

## 진행 상황

| 단계 (SDD 12장) | 상태 |
|---|---|
| 1일 차 오전 — 골격, 기준표 반입·검증, 날짜 계산 | 완료 |
| 1일 차 오후 — 정규화, 별칭 매칭, 판정 엔진, CLI | 예정 |
| 2일 차 오전 — Streamlit 화면, 패리티 테스트 | 예정 |
| 2일 차 오후 — 평가 스크립트, 성능표 | 예정 |

## 로컬 실행

Python 3.12 이상.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m pytest
```

설치 없이 테스트만 돌릴 때는 `python -m pytest`만 실행해도 됩니다(`pyproject.toml`이 `src`를 경로에 추가).

```python
from datetime import date
from mealfit_expiry import load_rule_table, period_dates

table = load_rule_table()                       # 버전·SHA-256 검증 후 로드
rule = table.by_name("달걀").rule_for("FRIDGE")
period_dates(date(2026, 12, 1), rule.duration_min, rule.duration_max, rule.duration_unit)
# (date(2026, 12, 22), date(2027, 1, 5))
```
