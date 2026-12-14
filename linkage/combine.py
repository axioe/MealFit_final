"""한 품목의 재구매 예측(소진일)과 보관 예측(권장 보관 날짜)을 이어 붙이는 순수 함수.

규칙
- 재료는 재구매 품목명이 보관 모델의 표준명과 정확히 같을 때만 연결한다. 비슷한 이름으로 추측하지 않는다.
- 보관 장소·조건은 호출하는 쪽이 사용자 선택을 넘긴다. 이 모듈은 기본 장소를 정하지 않는다(모름이면 보관 모델이 입력을 요청한다).
- 보관 모델이 날짜를 내지 못하면 그 상태와 사유 문구를 그대로 돌려준다.
- 소진일이 보관 날짜보다 늦으면 알리기만 한다. 권장 재구매일은 바꾸지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from mealfit_expiry import ItemInput, ItemResult, ReceiptInput, Ruleset, Status, predict_receipt

BASIS_MIN = "MIN"   # 보관 기준 범위의 최소 기간(권장 날짜). 기본값
BASIS_MAX = "MAX"   # 보관 기준 범위의 최대 기간

NOT_LINKED = "보관 모델의 표준 재료에 '{name}'이(가) 없어 연결하지 않았습니다."
LATE = "소진 전에 보관 기간이 지날 수 있음"
OK = "소진 전까지 보관 기간 안에 있음"
NO_DEPLETION = "소진일이 없어 보관 날짜와 비교하지 않았습니다."


@dataclass(frozen=True)
class StorageSide:
    """보관 모델 쪽 결과. linked가 False면 보관 모델을 부르지 않았다."""
    linked: bool
    ingredient_id: int | None = None
    standard_name: str | None = None
    result: ItemResult | None = None
    storage_date: date | None = None      # 비교에 쓰는 보관 날짜(없을 수 있다)
    reason: str = ""                       # 날짜가 없을 때 보여 줄 사유


@dataclass(frozen=True)
class LinkedView:
    verdict: str          # "LATE" | "OK" | "NO_STORAGE_DATE" | "NO_DEPLETION" | "NOT_LINKED"
    text: str             # 화면에 붙이는 한 줄


def find_standard_ingredient(ruleset: Ruleset, name: str) -> int | None:
    """표준명이 정확히 같은 재료의 id. 없으면 None."""
    for item in ruleset.table.ingredients.values():
        if item.name == name:
            return item.ingredient_id
    return None


def storage_input_for(raw_text: str, ingredient_id: int, location: str, condition_confirmed: bool | None,
                      started_on_purchase: bool | None) -> ItemInput:
    return ItemInput(
        raw_text=raw_text,
        storage_location=location,
        condition_confirmed=condition_confirmed,
        storage_started_on_purchase=started_on_purchase,
        override_ingredient_id=ingredient_id,
    )


def _date(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


def storage_side(ruleset: Ruleset, ingredient: str, raw_text: str, purchase_date: date, as_of: date,
                 location: str, condition_confirmed: bool | None, started_on_purchase: bool | None,
                 basis: str = BASIS_MIN) -> StorageSide:
    ingredient_id = find_standard_ingredient(ruleset, ingredient)
    if ingredient_id is None:
        return StorageSide(False, reason=NOT_LINKED.format(name=ingredient))
    item = storage_input_for(raw_text, ingredient_id, location, condition_confirmed, started_on_purchase)
    result = predict_receipt(
        ReceiptInput(items=(item,), purchase_date=purchase_date.isoformat(), as_of=as_of.isoformat()),
        ruleset=ruleset)[0]
    chosen = None
    if result.status == Status.LABEL_DATE:
        chosen = _date(result.date)
    elif result.status == Status.RECOMMENDED_DATE and result.rule is not None:
        chosen = _date(result.rule.max_date if basis == BASIS_MAX else result.rule.min_date)
    reason = "" if chosen else result.message
    return StorageSide(True, ingredient_id, result.applied_ingredient.name if result.applied_ingredient else None,
                       result, chosen, reason)


def compare_dates(depletion: date | None, side: StorageSide) -> LinkedView:
    if not side.linked:
        return LinkedView("NOT_LINKED", side.reason)
    if side.storage_date is None:
        return LinkedView("NO_STORAGE_DATE", side.reason)
    if depletion is None:
        return LinkedView("NO_DEPLETION", NO_DEPLETION)
    if depletion > side.storage_date:
        gap = (depletion - side.storage_date).days
        return LinkedView("LATE", f"{LATE} (소진 {depletion.isoformat()} · 보관 {side.storage_date.isoformat()}, {gap}일 차이)")
    return LinkedView("OK", f"{OK} (소진 {depletion.isoformat()} · 보관 {side.storage_date.isoformat()})")
