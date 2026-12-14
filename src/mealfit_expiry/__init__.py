"""MealFit 식재료 권장 보관 날짜 예측 모델 (규칙 기반).

1일 차 오전 범위: 기준표 로더와 날짜 계산. 정규화·식별·판정 엔진은 이후 단계에서 추가한다(docs/SDD.md 12장).
"""
from mealfit_expiry.dates import DateFormatError, add_duration, parse_iso_date, period_dates
from mealfit_expiry.rules import RuleTable, RulesetError, load_rule_table

__all__ = [
    "DateFormatError",
    "RuleTable",
    "RulesetError",
    "add_duration",
    "load_rule_table",
    "parse_iso_date",
    "period_dates",
]
