"""판정 파이프라인 (SDD 5.3).

우선순위: [1] 제품 표시 기한 → [2] 재료 식별 → [3] 조건 확인 → [4] 기준일 → [5] 날짜 계산.
식별은 표시 기한이 있어도 항상 먼저 계산해 자동 표준명을 결과에 남긴다(평가용).
코어는 오늘 날짜를 직접 읽지 않는다. 미래 날짜 검증이 필요하면 호출자가 as_of를 넘긴다.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any, Iterable

from mealfit_expiry.dates import DateFormatError, parse_iso_date, period_dates
from mealfit_expiry.matcher import AliasTable, ExactAliasMatcher, Matcher, load_alias_table
from mealfit_expiry.models import (
    LABEL_KIND_KO,
    LOCATION_KO,
    IngredientRef,
    ItemInput,
    ItemResult,
    LabelDateKind,
    MatchMethod,
    ReceiptInput,
    RuleApplication,
    SourceRef,
    Status,
    StorageLocation,
)
from mealfit_expiry.normalize import normalize_text
from mealfit_expiry.rules import Ingredient, Rule, RuleTable, load_rule_table

DISCLAIMER = (
    "식재료와 보관 조건을 기준으로 산정한 권장 보관 날짜입니다. "
    "실제 제품의 소비기한이나 식품의 안전성을 보장하지 않습니다."
)
_LOCATION_CONDITION = {
    "FRIDGE": "냉장0~4°C 보관 기준",
    "FREEZER": "-18°C 이하 냉동 보관 기준",
    "PANTRY": "서늘하고 건조한 실온 보관 기준",
}


@dataclass(frozen=True)
class Ruleset:
    """기준표 + 별칭 사전. 한 번 로드해 재사용한다."""

    table: RuleTable
    aliases: AliasTable

    @property
    def reference_version(self) -> str:
        return self.table.reference_version

    @property
    def alias_version(self) -> str:
        return self.aliases.alias_version

    def ingredient_ref(self, ingredient_id: int) -> IngredientRef | None:
        ingredient = self.table.ingredients.get(ingredient_id)
        return IngredientRef(ingredient.ingredient_id, ingredient.name) if ingredient else None


def load_ruleset(
    rules_path: str | Path | None = None,
    aliases_path: str | Path | None = None,
    *,
    expected_sha256: str | None = None,
) -> Ruleset:
    table = load_rule_table(rules_path, expected_sha256=expected_sha256)
    return Ruleset(table=table, aliases=load_alias_table(table, aliases_path))


_DEFAULT: Ruleset | None = None


def default_ruleset() -> Ruleset:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = load_ruleset()
    return _DEFAULT


class _RowError(Exception):
    """행 하나를 INVALID_INPUT으로 끝내기 위한 내부 신호."""

    def __init__(self, reason_code: str, message: str, missing: tuple[str, ...] = ()):
        super().__init__(message)
        self.reason_code = reason_code
        self.message = message
        self.missing = missing


@dataclass(frozen=True)
class _ReceiptDates:
    purchase: date | None
    purchase_error: str | None   # reason_code
    as_of: date | None


def predict_receipt(
    receipt: ReceiptInput | dict[str, Any],
    *,
    ruleset: Ruleset | None = None,
    matcher: Matcher | None = None,
) -> list[ItemResult]:
    """영수증 한 장의 품목을 입력 순서대로 판정한다. 결과 길이 = 입력 품목 수."""
    if isinstance(receipt, dict):
        receipt = ReceiptInput.from_dict(receipt)
    ruleset = ruleset or default_ruleset()
    matcher = matcher or ExactAliasMatcher(ruleset.table, ruleset.aliases)
    dates = _receipt_dates(receipt)
    return [
        _safe_predict(line_no, item, dates, ruleset, matcher)
        for line_no, item in enumerate(receipt.items, start=1)
    ]


def predict_item(
    item: ItemInput,
    *,
    purchase_date: str | None = None,
    as_of: str | None = None,
    ruleset: Ruleset | None = None,
    matcher: Matcher | None = None,
) -> ItemResult:
    return predict_receipt(
        ReceiptInput(items=(item,), purchase_date=purchase_date, as_of=as_of), ruleset=ruleset, matcher=matcher
    )[0]


@dataclass(frozen=True)
class RulePreview:
    """화면에서 조건 확인을 받기 전에 보여줄 규칙 요약. 판정에는 쓰지 않는다."""

    state_label: str
    range_text: str
    conditions: tuple[str, ...]


def describe_rule(ruleset: Ruleset, ingredient_id: int | None, storage_location: str) -> RulePreview | None:
    """(재료, 보관 장소)의 규칙 조건 문구. 규칙이 없거나 안내 전용이면 None."""
    ingredient = ruleset.table.ingredients.get(ingredient_id) if ingredient_id is not None else None
    if ingredient is None or storage_location not in _LOCATION_CONDITION:
        return None
    rule = ingredient.rule_for(storage_location)
    if rule is None:
        return None
    return RulePreview(rule.state_label, _range_text(rule), _rule_conditions(rule))


def without_overrides(receipt: ReceiptInput) -> ReceiptInput:
    """자동 판정(채점 대상)을 얻기 위해 사용자 수정 표준명을 지운 입력."""
    return replace(receipt, items=tuple(replace(i, override_ingredient_id=None) for i in receipt.items))


# --- 내부 구현 ----------------------------------------------------------------

def _receipt_dates(receipt: ReceiptInput) -> _ReceiptDates:
    as_of = None
    if receipt.as_of is not None:
        try:
            as_of = parse_iso_date(receipt.as_of)
        except DateFormatError:
            as_of = None  # 기준일이 잘못돼도 미래 검증만 생략하고 판정은 계속한다
    if receipt.purchase_date is None:
        return _ReceiptDates(None, None, as_of)
    try:
        purchase = parse_iso_date(receipt.purchase_date)
    except DateFormatError:
        return _ReceiptDates(None, "PURCHASE_DATE_INVALID", as_of)
    if as_of is not None and purchase > as_of:
        return _ReceiptDates(None, "PURCHASE_DATE_IN_FUTURE", as_of)
    return _ReceiptDates(purchase, None, as_of)


def _safe_predict(line_no: int, item: ItemInput, dates: _ReceiptDates, ruleset: Ruleset, matcher: Matcher) -> ItemResult:
    raw_text = item.raw_text if isinstance(item.raw_text, str) else ""
    normalized = normalize_text(raw_text)
    base = dict(
        line_no=line_no,
        raw_text=raw_text,
        normalized_text=normalized,
        reference_version=ruleset.reference_version,
        alias_version=ruleset.alias_version,
        matcher=getattr(matcher, "name", type(matcher).__name__),
    )
    try:
        match = matcher.match(normalized)
    except Exception:  # noqa: BLE001 - 식별기 오류도 행 결과로 바꾼다
        return ItemResult(**base, auto_ingredient=None, match_method=MatchMethod.NONE.value, candidates=(),
                          suggestions=(), applied_ingredient=None, is_user_override=False,
                          status=Status.INVALID_INPUT, reason_code="INTERNAL_ERROR",
                          message="처리 중 오류가 발생했습니다. 이 행을 다시 확인해 주세요.")
    base.update(
        auto_ingredient=match.ingredient,
        match_method=match.method.value,
        candidates=match.candidates,
        suggestions=match.suggestions,
        applied_ingredient=match.ingredient,
        is_user_override=False,
    )
    try:
        return _decide(item, match.method, dates, ruleset, base)
    except _RowError as error:
        return ItemResult(**base, status=Status.INVALID_INPUT, reason_code=error.reason_code,
                          message=error.message, missing_fields=error.missing)
    except Exception:  # noqa: BLE001 - 한 행의 예기치 못한 오류가 다른 행을 막지 않게 한다
        return ItemResult(**base, status=Status.INVALID_INPUT, reason_code="INTERNAL_ERROR",
                          message="처리 중 오류가 발생했습니다. 이 행을 다시 확인해 주세요.")


def _decide(item: ItemInput, method: MatchMethod, dates: _ReceiptDates, ruleset: Ruleset, base: dict) -> ItemResult:
    _validate_item(item)

    # 사용자 수정 표준명
    if item.override_ingredient_id is not None:
        override = ruleset.ingredient_ref(item.override_ingredient_id) if type(item.override_ingredient_id) is int else None
        if override is None:
            raise _RowError("OVERRIDE_INVALID", "수정한 표준 재료가 기준표에 없습니다.", ("override_ingredient_id",))
        base.update(applied_ingredient=override, is_user_override=True)

    # [1] 제품 표시 기한 우선
    if item.label_date is not None:
        try:
            label = parse_iso_date(item.label_date)
        except DateFormatError:
            raise _RowError("LABEL_DATE_INVALID", "포장 표시 기한을 YYYY-MM-DD 형식으로 다시 입력해 주세요.",
                            ("label_date",)) from None
        kind = item.label_date_kind
        if kind == LabelDateKind.UNKNOWN.value:
            message = "제품에 표시된 날짜입니다. 포장의 날짜 종류(소비기한·유통기한 등)를 확인해 주세요."
        else:
            message = f"제품 표시 {LABEL_KIND_KO[kind]}입니다. 모델이 계산한 날짜로 바꾸지 않습니다."
        return ItemResult(**base, status=Status.LABEL_DATE, reason_code="LABEL_DATE_PROVIDED", message=message,
                          date=label.isoformat(), date_source="PRODUCT_LABEL", label_date_kind=kind)

    # [2] 재료 식별
    applied: IngredientRef | None = base["applied_ingredient"]
    if applied is None:
        ambiguous = method == MatchMethod.AMBIGUOUS
        return ItemResult(**base, status=Status.NEEDS_INGREDIENT,
                          reason_code="INGREDIENT_AMBIGUOUS" if ambiguous else "INGREDIENT_UNMATCHED",
                          message="재료 확인 필요: 표준 재료를 선택해 주세요.", missing_fields=("override_ingredient_id",))
    ingredient = ruleset.table.ingredients[applied.id]

    # [3] 조건 확인
    if ingredient.status == "GUIDANCE_ONLY":
        guidance = ingredient.guidance
        return ItemResult(**base, status=Status.GUIDANCE_ONLY, reason_code=guidance.type, message=guidance.message,
                          guidance_type=guidance.type, conditions=guidance.conditions,
                          sources=_sources(ruleset.table, guidance.source_ids))
    location = item.storage_location
    if location == StorageLocation.UNKNOWN.value:
        return ItemResult(**base, status=Status.NEEDS_INPUT, reason_code="STORAGE_LOCATION_REQUIRED",
                          message="보관 장소(냉장·냉동·실온)를 선택해 주세요.", missing_fields=("storage_location",),
                          conditions=_available_locations(ingredient))
    rule = ingredient.rule_for(location)
    if rule is None:
        return _no_rule(base, ruleset, ingredient, "NO_RULE_FOR_LOCATION",
                        f"해당 조건 기준 없음: {LOCATION_KO[location]} 보관 기준이 없습니다. {ingredient.guidance.message}")
    required = _rule_conditions(rule)
    if item.condition_confirmed is None:
        return ItemResult(**base, status=Status.NEEDS_INPUT, reason_code="CONDITION_CONFIRMATION_REQUIRED",
                          message=f"'{rule.state_label}' 기준입니다. 아래 조건에 해당하는지 확인해 주세요.",
                          missing_fields=("condition_confirmed",), conditions=required,
                          guidance_type="DURATION", sources=_sources(ruleset.table, rule.source_ids))
    if item.condition_confirmed is False:
        return _no_rule(base, ruleset, ingredient, "CONDITION_NOT_MET",
                        f"해당 조건 기준 없음: '{rule.state_label}' 조건에 해당하지 않아 날짜를 계산하지 않습니다. "
                        "제품 표시를 확인해 직접 입력해 주세요.")

    # [4] 기준일 (v2 기준표의 모든 규칙: 구입 후 바로 보관을 시작한 날)
    anchor, anchor_type = _anchor(item, dates)
    if anchor is None:
        return ItemResult(**base, status=Status.NEEDS_INPUT, reason_code=anchor_type,
                          message=_ANCHOR_MESSAGES[anchor_type], missing_fields=_ANCHOR_MISSING[anchor_type],
                          conditions=required)

    # [5] 날짜 계산: 공개 범위의 최소 기간을 권장 날짜로
    low, high = period_dates(anchor, rule.duration_min, rule.duration_max, rule.duration_unit)
    application = RuleApplication(
        rule_id=rule.rule_id, state_label=rule.state_label, storage_location=rule.storage_location,
        duration_min=rule.duration_min, duration_max=rule.duration_max, duration_unit=rule.duration_unit,
        anchor_type=anchor_type, anchor_date=anchor.isoformat(), min_date=low.isoformat(), max_date=high.isoformat(),
        selection_policy=ruleset.table.selection_policy, conditions=required,
        limitations=(DISCLAIMER, *rule.limitations),
    )
    return ItemResult(**base, status=Status.RECOMMENDED_DATE, reason_code="RULE_APPLIED",
                      message=f"권장 보관 날짜 · {_range_text(rule)} 중 최소 기간 적용", date=low.isoformat(),
                      date_source="STORAGE_RULE", rule=application, guidance_type="DURATION", conditions=required,
                      sources=_sources(ruleset.table, rule.source_ids))


_ANCHOR_MESSAGES = {
    "PURCHASE_DATE_REQUIRED": "구매 직후 보관을 시작했다면 구매일을 입력해 주세요.",
    "PURCHASE_DATE_INVALID": "구매일을 YYYY-MM-DD 형식으로 다시 입력해 주세요.",
    "PURCHASE_DATE_IN_FUTURE": "구매일이 오늘 이후입니다. 구매일을 확인해 주세요.",
    "ANCHOR_DATE_REQUIRED": "구매 직후 보관을 시작했는지 확인하거나 실제 보관 시작일을 입력해 주세요.",
}
_ANCHOR_MISSING = {
    "PURCHASE_DATE_REQUIRED": ("purchase_date",),
    "PURCHASE_DATE_INVALID": ("purchase_date",),
    "PURCHASE_DATE_IN_FUTURE": ("purchase_date",),
    "ANCHOR_DATE_REQUIRED": ("storage_started_on_purchase", "anchor_date"),
}


def _anchor(item: ItemInput, dates: _ReceiptDates) -> tuple[date | None, str]:
    """(기준일, anchor_type) 또는 (None, 요청 사유 코드). 구매일을 다른 시점(개봉일 등)으로 대입하지 않는다."""
    if item.storage_started_on_purchase is True:
        if dates.purchase_error == "PURCHASE_DATE_INVALID":
            raise _RowError("PURCHASE_DATE_INVALID", _ANCHOR_MESSAGES["PURCHASE_DATE_INVALID"], ("purchase_date",))
        if dates.purchase_error == "PURCHASE_DATE_IN_FUTURE":
            raise _RowError("PURCHASE_DATE_IN_FUTURE", _ANCHOR_MESSAGES["PURCHASE_DATE_IN_FUTURE"], ("purchase_date",))
        if dates.purchase is None:
            return None, "PURCHASE_DATE_REQUIRED"
        if item.anchor_date is not None and _parse_anchor(item.anchor_date) != dates.purchase:
            raise _RowError("ANCHOR_CONFLICT", "구매 직후 보관으로 선택했는데 보관 시작일이 구매일과 다릅니다.",
                            ("storage_started_on_purchase", "anchor_date"))
        return dates.purchase, "PURCHASE_DATE"
    if item.anchor_date is not None:
        anchor = _parse_anchor(item.anchor_date)
        if dates.purchase is not None and anchor < dates.purchase:
            raise _RowError("ANCHOR_BEFORE_PURCHASE", "보관 시작일이 구매일보다 앞섭니다.", ("anchor_date",))
        if dates.as_of is not None and anchor > dates.as_of:
            raise _RowError("ANCHOR_DATE_IN_FUTURE", "보관 시작일이 오늘 이후입니다.", ("anchor_date",))
        return anchor, "USER_ANCHOR_DATE"
    return None, "ANCHOR_DATE_REQUIRED"


def _parse_anchor(value: str) -> date:
    try:
        return parse_iso_date(value)
    except DateFormatError:
        raise _RowError("ANCHOR_DATE_INVALID", "보관 시작일을 YYYY-MM-DD 형식으로 다시 입력해 주세요.",
                        ("anchor_date",)) from None


def _validate_item(item: ItemInput) -> None:
    if not isinstance(item.raw_text, str):
        raise _RowError("RAW_TEXT_INVALID", "품목 원문이 문자열이 아닙니다.", ("raw_text",))
    if item.storage_location not in StorageLocation._value2member_map_:
        raise _RowError("STORAGE_LOCATION_INVALID", "보관 장소 값이 올바르지 않습니다.", ("storage_location",))
    if item.label_date_kind not in LabelDateKind._value2member_map_:
        raise _RowError("LABEL_DATE_KIND_INVALID", "표시 날짜 종류 값이 올바르지 않습니다.", ("label_date_kind",))
    for name in ("condition_confirmed", "storage_started_on_purchase"):
        if getattr(item, name) not in (None, True, False):
            raise _RowError(f"{name.upper()}_INVALID", f"{name} 값은 true/false여야 합니다.", (name,))


def _no_rule(base: dict, ruleset: Ruleset, ingredient: Ingredient, reason: str, message: str) -> ItemResult:
    return ItemResult(**base, status=Status.NO_RULE_FOR_CONDITION, reason_code=reason, message=message,
                      guidance_type=ingredient.guidance.type, conditions=_available_locations(ingredient),
                      sources=_sources(ruleset.table, ingredient.guidance.source_ids))


def _available_locations(ingredient: Ingredient) -> tuple[str, ...]:
    if not ingredient.rules:
        return ()
    labels = ", ".join(f"{LOCATION_KO[r.storage_location]}({r.state_label})" for r in ingredient.rules)
    return (f"기준이 있는 보관 조건: {labels}",)


def _rule_conditions(rule: Rule) -> tuple[str, ...]:
    """기존 StorageRuleService.rule_conditions와 같은 문구 구성."""
    return tuple(dict.fromkeys([
        f"{rule.state_label} 기준",
        _LOCATION_CONDITION[rule.storage_location],
        rule.anchor_condition,
        *rule.conditions,
        "개봉 또는 보관 조건 변경 시 날짜가 달라질 수 있음",
        "위 기준과 실제 보관 상태가 다르거나 확인하기 어려우면 직접 입력",
    ]))


_UNIT_KO = {"Days": "일", "Weeks": "주", "Months": "개월", "Years": "년"}


def _range_text(rule: Rule) -> str:
    unit = _UNIT_KO[rule.duration_unit]
    if rule.duration_min == rule.duration_max:
        return f"{rule.duration_min}{unit}"
    return f"{rule.duration_min}~{rule.duration_max}{unit}"


def _sources(table: RuleTable, keys: Iterable[str]) -> tuple[SourceRef, ...]:
    return tuple(
        SourceRef(id=k, title=table.sources[k].title, publisher=table.sources[k].publisher, url=table.sources[k].url)
        for k in keys
    )
