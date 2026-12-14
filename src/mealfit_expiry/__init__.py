"""MealFit 식재료 권장 보관 날짜 예측 모델 (규칙 기반). 설계: SDD 문서(Google Drive)"""
from mealfit_expiry.dates import DateFormatError, add_duration, parse_iso_date, period_dates
from mealfit_expiry.engine import (
    DISCLAIMER,
    Ruleset,
    default_ruleset,
    load_ruleset,
    predict_item,
    predict_receipt,
    without_overrides,
)
from mealfit_expiry.matcher import ExactAliasMatcher, MatchResult
from mealfit_expiry.models import (
    IngredientRef,
    ItemInput,
    ItemResult,
    LabelDateKind,
    MatchMethod,
    ReceiptInput,
    Status,
    StorageLocation,
)
from mealfit_expiry.normalize import normalize_text
from mealfit_expiry.rules import RuleTable, RulesetError, load_rule_table

__all__ = [
    "DISCLAIMER", "DateFormatError", "ExactAliasMatcher", "IngredientRef", "ItemInput", "ItemResult",
    "LabelDateKind", "MatchMethod", "MatchResult", "ReceiptInput", "RuleTable", "Ruleset", "RulesetError",
    "Status", "StorageLocation", "add_duration", "default_ruleset", "load_rule_table", "load_ruleset",
    "normalize_text", "parse_iso_date", "period_dates", "predict_item", "predict_receipt", "without_overrides",
]
