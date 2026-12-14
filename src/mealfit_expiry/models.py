"""예측 모델의 입력·출력 자료형 (SDD 4.3·4.4).

입력 필드는 일부러 느슨한 타입(str, bool | None)을 받는다. 잘못된 값은 엔진이 해당 행의
INVALID_INPUT으로 바꿔 다른 행 처리를 막지 않기 위해서다.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from enum import Enum
from typing import Any


class StorageLocation(str, Enum):
    FRIDGE = "FRIDGE"
    FREEZER = "FREEZER"
    PANTRY = "PANTRY"
    UNKNOWN = "UNKNOWN"


class LabelDateKind(str, Enum):
    USE_BY = "USE_BY"            # 소비기한
    SELL_BY = "SELL_BY"          # 유통기한
    BEST_BEFORE = "BEST_BEFORE"  # 품질유지기한
    UNKNOWN = "UNKNOWN"


LABEL_KIND_KO = {
    "USE_BY": "소비기한",
    "SELL_BY": "유통기한",
    "BEST_BEFORE": "품질유지기한",
    "UNKNOWN": "표시 날짜",
}
LOCATION_KO = {"FRIDGE": "냉장", "FREEZER": "냉동", "PANTRY": "실온", "UNKNOWN": "모름"}


class Status(str, Enum):
    LABEL_DATE = "LABEL_DATE"
    RECOMMENDED_DATE = "RECOMMENDED_DATE"
    GUIDANCE_ONLY = "GUIDANCE_ONLY"
    NEEDS_INGREDIENT = "NEEDS_INGREDIENT"
    NEEDS_INPUT = "NEEDS_INPUT"
    NO_RULE_FOR_CONDITION = "NO_RULE_FOR_CONDITION"
    INVALID_INPUT = "INVALID_INPUT"


DATE_STATUSES = frozenset({Status.LABEL_DATE, Status.RECOMMENDED_DATE})


class MatchMethod(str, Enum):
    STANDARD_NAME = "STANDARD_NAME"
    ALIAS = "ALIAS"
    AMBIGUOUS = "AMBIGUOUS"
    NONE = "NONE"
    # 비교 실험용 매처가 쓰는 값 (eval/systems.py)
    FUZZY = "FUZZY"
    SUBSTRING = "SUBSTRING"


@dataclass(frozen=True)
class ItemInput:
    raw_text: str
    storage_location: str = StorageLocation.UNKNOWN.value
    condition_confirmed: bool | None = None
    storage_started_on_purchase: bool | None = None
    anchor_date: str | None = None
    label_date: str | None = None
    label_date_kind: str = LabelDateKind.UNKNOWN.value
    override_ingredient_id: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ItemInput":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"알 수 없는 품목 입력 필드: {sorted(unknown)}")
        if "raw_text" not in data:
            raise ValueError("raw_text가 필요합니다")
        values = dict(data)
        for key in ("storage_location", "label_date_kind"):
            if isinstance(values.get(key), Enum):
                values[key] = values[key].value
        return cls(**values)


@dataclass(frozen=True)
class ReceiptInput:
    items: tuple[ItemInput, ...]
    purchase_date: str | None = None
    as_of: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "items", tuple(self.items))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReceiptInput":
        unknown = set(data) - {"items", "purchase_date", "as_of"}
        if unknown:
            raise ValueError(f"알 수 없는 영수증 입력 필드: {sorted(unknown)}")
        items = data.get("items")
        if not isinstance(items, list):
            raise ValueError("items는 목록이어야 합니다")
        return cls(
            items=tuple(ItemInput.from_dict(i) if isinstance(i, dict) else ItemInput(raw_text=i) for i in items),
            purchase_date=data.get("purchase_date"),
            as_of=data.get("as_of"),
        )

    @classmethod
    def from_text(cls, text: str, purchase_date: str | None = None, as_of: str | None = None) -> "ReceiptInput":
        """붙여넣은 영수증 텍스트를 품목당 한 줄로 나눈다. 빈 줄은 건너뛴다."""
        lines = [line.strip() for line in text.splitlines()]
        return cls(items=tuple(ItemInput(raw_text=line) for line in lines if line),
                   purchase_date=purchase_date, as_of=as_of)


@dataclass(frozen=True)
class IngredientRef:
    id: int
    name: str


@dataclass(frozen=True)
class SourceRef:
    id: str
    title: str
    publisher: str
    url: str


@dataclass(frozen=True)
class RuleApplication:
    rule_id: str
    state_label: str
    storage_location: str
    duration_min: int
    duration_max: int
    duration_unit: str
    anchor_type: str          # PURCHASE_DATE | USER_ANCHOR_DATE
    anchor_date: str
    min_date: str             # 권장 날짜
    max_date: str
    selection_policy: str
    conditions: tuple[str, ...]
    limitations: tuple[str, ...]


@dataclass(frozen=True)
class ItemResult:
    line_no: int
    raw_text: str
    normalized_text: str
    auto_ingredient: IngredientRef | None
    match_method: str
    candidates: tuple[IngredientRef, ...]
    suggestions: tuple[IngredientRef, ...]
    applied_ingredient: IngredientRef | None
    is_user_override: bool
    status: Status
    reason_code: str
    message: str
    missing_fields: tuple[str, ...] = ()
    date: str | None = None
    date_source: str | None = None        # PRODUCT_LABEL | STORAGE_RULE
    label_date_kind: str | None = None
    rule: RuleApplication | None = None
    guidance_type: str | None = None
    conditions: tuple[str, ...] = ()
    sources: tuple[SourceRef, ...] = ()
    reference_version: str = ""
    alias_version: str = ""
    matcher: str = "exact-alias"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return _lists(data)


def _lists(value: Any) -> Any:
    """튜플을 리스트로 바꿔 JSON 비교·직렬화를 안정적으로 만든다."""
    if isinstance(value, dict):
        return {k: _lists(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_lists(v) for v in value]
    return value


__all__ = [
    "DATE_STATUSES", "IngredientRef", "ItemInput", "ItemResult", "LABEL_KIND_KO", "LOCATION_KO",
    "LabelDateKind", "MatchMethod", "ReceiptInput", "RuleApplication", "SourceRef", "Status",
    "StorageLocation",
]
