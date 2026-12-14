"""보관 기준표를 읽고 무결성을 검증한다.

기준표는 MEALFIT_DL_LLM에서 바이트 그대로 반입한 JSON이다(ASSETS 문서, Google Drive).
검증에 실패하면 조용히 넘어가지 않고 RulesetError를 낸다. 엔진이 처리하지 못하는
규칙(개봉 후 규칙, 다른 기준 시점 등)이 들어오면 로드 단계에서 막는다.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).with_name("data")

# 패키지에 포함된 기준표: 파일명 -> (referenceVersion, 원본 바이트의 SHA-256)
PINNED_TABLES: dict[str, tuple[str, str]] = {
    "storage-rules-20261202-v2.json": (
        "storage-rules-20261202-v2",
        "4aa078b7bcfb2ebce1d5b06d073cd09d7aa6377518c3299a944254970efb838f",
    ),
}
DEFAULT_TABLE = "storage-rules-20261202-v2.json"

STORAGE_LOCATIONS = ("FRIDGE", "FREEZER", "PANTRY")
DURATION_UNITS = ("Days", "Weeks", "Months", "Years")
INGREDIENT_STATUSES = ("PARTIAL", "GUIDANCE_ONLY")
GUIDANCE_TYPES = (
    "STORAGE_CONDITION_REQUIRED",
    "PRODUCT_LABEL",
    "NO_FIXED_PERIOD",
    "CONDITION_SPECIFIC",
    "OPENING_DATE_REQUIRED",
)
# 엔진이 지원하는 기준 시점과 선택 정책. 다른 값이 오면 엔진 확장 전까지 로드를 거부한다.
SUPPORTED_ANCHORS = ("STOCKED_ON_COLD_STORAGE_START",)
SUPPORTED_SELECTION_POLICY = "MINIMUM_OF_PUBLISHED_RANGE"
EXPECTED_INGREDIENT_COUNT = 59


class RulesetError(ValueError):
    """기준표가 손상됐거나 엔진이 처리할 수 없는 내용을 담고 있음."""


@dataclass(frozen=True)
class Source:
    source_id: str
    title: str
    publisher: str
    url: str
    checked_on: str
    usage: str


@dataclass(frozen=True)
class Rule:
    rule_id: str
    storage_location: str
    food_state: str
    state_label: str
    is_opened: bool
    duration_min: int
    duration_max: int
    duration_unit: str
    period_anchor: str
    anchor_condition: str
    conditions: tuple[str, ...]
    limitations: tuple[str, ...]
    source_ids: tuple[str, ...]


@dataclass(frozen=True)
class Guidance:
    type: str
    message: str
    conditions: tuple[str, ...]
    source_ids: tuple[str, ...]


@dataclass(frozen=True)
class Ingredient:
    ingredient_id: int
    name: str
    status: str
    rules: tuple[Rule, ...]
    guidance: Guidance
    review_reason: str

    def rule_for(self, storage_location: str) -> Rule | None:
        """보관 장소에 맞는 규칙. 로드 검증으로 장소당 최대 1개가 보장된다."""
        for rule in self.rules:
            if rule.storage_location == storage_location:
                return rule
        return None


@dataclass(frozen=True)
class RuleTable:
    reference_version: str
    schema_version: Any
    selection_policy: str
    sha256: str
    sources: dict[str, Source]
    ingredients: dict[int, Ingredient]

    def by_name(self, name: str) -> Ingredient | None:
        for ingredient in self.ingredients.values():
            if ingredient.name == name:
                return ingredient
        return None


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def load_rule_table(path: str | Path | None = None, *, expected_sha256: str | None = None) -> RuleTable:
    """기준표를 읽어 검증한다.

    path를 생략하면 패키지에 고정된 기본 기준표를 쓴다. 다른 파일을 쓰려면
    expected_sha256을 반드시 함께 넘겨 어떤 버전으로 평가했는지 남게 한다.
    """
    if path is None:
        path = DATA_DIR / DEFAULT_TABLE
    path = Path(path)
    pinned = PINNED_TABLES.get(path.name) if path.parent.resolve() == DATA_DIR.resolve() else None
    if expected_sha256 is None:
        if pinned is None:
            raise RulesetError(f"고정되지 않은 기준표입니다. expected_sha256을 지정해 주세요: {path}")
        expected_sha256 = pinned[1]

    raw = path.read_bytes()
    actual = sha256_bytes(raw)
    if actual != expected_sha256.lower():
        raise RulesetError(f"기준표 SHA-256 불일치: expected={expected_sha256} actual={actual} ({path})")
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RulesetError(f"기준표 JSON을 읽을 수 없습니다: {path}") from error

    table = parse_rule_table(data, sha256=actual)
    if pinned is not None and table.reference_version != pinned[0]:
        raise RulesetError(
            f"기준표 버전 불일치: 파일명 기준 {pinned[0]}, 내용 {table.reference_version}"
        )
    return table


def parse_rule_table(data: Any, *, sha256: str = "") -> RuleTable:
    """JSON 객체를 검증된 RuleTable로 변환한다. 테스트에서 변형된 dict를 넣어 검증 경로를 확인한다."""
    _require(isinstance(data, dict), "기준표 최상위는 객체여야 합니다")
    for key in ("referenceVersion", "selectionPolicy", "sources", "ingredients", "counts"):
        _require(key in data, f"기준표에 {key}가 없습니다")
    reference_version = data["referenceVersion"]
    _require(isinstance(reference_version, str) and reference_version, "referenceVersion이 비어 있습니다")
    _require(
        data["selectionPolicy"] == SUPPORTED_SELECTION_POLICY,
        f"지원하지 않는 selectionPolicy: {data['selectionPolicy']!r}",
    )

    sources = _parse_sources(data["sources"])
    raw_ingredients = data["ingredients"]
    _require(isinstance(raw_ingredients, list), "ingredients는 목록이어야 합니다")
    _require(
        len(raw_ingredients) == EXPECTED_INGREDIENT_COUNT,
        f"표준 재료는 {EXPECTED_INGREDIENT_COUNT}종이어야 합니다 (실제 {len(raw_ingredients)})",
    )

    ingredients: dict[int, Ingredient] = {}
    names: set[str] = set()
    rule_ids: set[str] = set()
    for raw in raw_ingredients:
        ingredient = _parse_ingredient(raw, sources)
        _require(ingredient.ingredient_id not in ingredients, f"중복 ingredientId: {ingredient.ingredient_id}")
        _require(ingredient.name not in names, f"중복 ingredientName: {ingredient.name}")
        for rule in ingredient.rules:
            _require(rule.rule_id not in rule_ids, f"중복 ruleId: {rule.rule_id}")
            rule_ids.add(rule.rule_id)
        ingredients[ingredient.ingredient_id] = ingredient
        names.add(ingredient.name)

    _check_counts(data["counts"], ingredients)
    return RuleTable(
        reference_version=reference_version,
        schema_version=data.get("schemaVersion"),
        selection_policy=data["selectionPolicy"],
        sha256=sha256,
        sources=sources,
        ingredients=ingredients,
    )


def _parse_sources(raw: Any) -> dict[str, Source]:
    _require(isinstance(raw, dict) and raw, "sources가 비어 있습니다")
    sources = {}
    for key, value in raw.items():
        _require(isinstance(value, dict), f"출처 {key} 형식 오류")
        _require(isinstance(value.get("url"), str) and value["url"], f"출처 {key}에 url이 없습니다")
        sources[key] = Source(
            source_id=key,
            title=str(value.get("title", "")),
            publisher=str(value.get("publisher", "")),
            url=value["url"],
            checked_on=str(value.get("checkedOn", "")),
            usage=str(value.get("usage", "")),
        )
    return sources


def _parse_ingredient(raw: Any, sources: dict[str, Source]) -> Ingredient:
    _require(isinstance(raw, dict), "재료 항목 형식 오류")
    identifier = raw.get("ingredientId")
    _require(type(identifier) is int and identifier > 0, f"잘못된 ingredientId: {identifier!r}")
    label = f"재료 {identifier}"
    name = raw.get("ingredientName")
    _require(isinstance(name, str) and name.strip() == name and name, f"{label}: ingredientName 오류")
    status = raw.get("status")
    _require(status in INGREDIENT_STATUSES, f"{label}: 알 수 없는 status {status!r}")

    raw_rules = raw.get("rules")
    _require(isinstance(raw_rules, list), f"{label}: rules는 목록이어야 합니다")
    rules = tuple(_parse_rule(r, sources, label) for r in raw_rules)
    _require(
        (status == "GUIDANCE_ONLY") == (len(rules) == 0),
        f"{label}: GUIDANCE_ONLY와 규칙 유무가 맞지 않습니다",
    )
    locations = [r.storage_location for r in rules]
    _require(len(locations) == len(set(locations)), f"{label}: 같은 보관 장소의 규칙이 2개 이상입니다")

    raw_guidance = raw.get("guidance")
    _require(isinstance(raw_guidance, dict), f"{label}: guidance가 없습니다")
    guidance = Guidance(
        type=raw_guidance.get("type"),
        message=raw_guidance.get("message"),
        conditions=_str_tuple(raw_guidance.get("conditions", []), f"{label}: guidance.conditions"),
        source_ids=_source_ids(raw_guidance.get("sourceIds", []), sources, f"{label}: guidance", allow_empty=True),
    )
    _require(guidance.type in GUIDANCE_TYPES, f"{label}: 알 수 없는 guidance.type {guidance.type!r}")
    _require(isinstance(guidance.message, str) and guidance.message, f"{label}: guidance.message가 비어 있습니다")

    review = raw.get("review") or {}
    return Ingredient(
        ingredient_id=identifier,
        name=name,
        status=status,
        rules=rules,
        guidance=guidance,
        review_reason=str(review.get("reason", "")),
    )


def _parse_rule(raw: Any, sources: dict[str, Source], owner: str) -> Rule:
    _require(isinstance(raw, dict), f"{owner}: 규칙 형식 오류")
    rule_id = raw.get("ruleId")
    _require(isinstance(rule_id, str) and rule_id, f"{owner}: ruleId가 없습니다")
    label = f"{owner} / {rule_id}"

    location = raw.get("storageLocation")
    _require(location in STORAGE_LOCATIONS, f"{label}: 알 수 없는 storageLocation {location!r}")
    unit = raw.get("durationUnit")
    _require(unit in DURATION_UNITS, f"{label}: 알 수 없는 durationUnit {unit!r}")
    low, high = raw.get("durationMin"), raw.get("durationMax")
    _require(
        type(low) is int and type(high) is int and 0 < low <= high,
        f"{label}: 기간은 0 < durationMin <= durationMax 정수여야 합니다 ({low!r}, {high!r})",
    )
    anchor = raw.get("periodAnchor")
    _require(anchor in SUPPORTED_ANCHORS, f"{label}: 엔진이 지원하지 않는 periodAnchor {anchor!r}")
    _require(raw.get("isOpened") is False, f"{label}: 개봉 후 규칙은 아직 지원하지 않습니다")
    for key in ("foodState", "stateLabel", "anchorCondition"):
        _require(isinstance(raw.get(key), str) and raw[key], f"{label}: {key}가 비어 있습니다")

    return Rule(
        rule_id=rule_id,
        storage_location=location,
        food_state=raw["foodState"],
        state_label=raw["stateLabel"],
        is_opened=False,
        duration_min=low,
        duration_max=high,
        duration_unit=unit,
        period_anchor=anchor,
        anchor_condition=raw["anchorCondition"],
        conditions=_str_tuple(raw.get("conditions", []), f"{label}: conditions"),
        limitations=_str_tuple(raw.get("limitations", []), f"{label}: limitations"),
        source_ids=_source_ids(raw.get("sourceIds"), sources, label, allow_empty=False),
    )


def _source_ids(raw: Any, sources: dict[str, Source], label: str, *, allow_empty: bool) -> tuple[str, ...]:
    _require(isinstance(raw, list), f"{label}: sourceIds는 목록이어야 합니다")
    _require(allow_empty or raw, f"{label}: 근거 출처가 없습니다")
    for key in raw:
        _require(key in sources, f"{label}: 존재하지 않는 출처 {key!r}")
    return tuple(raw)


def _str_tuple(raw: Any, label: str) -> tuple[str, ...]:
    _require(isinstance(raw, list) and all(isinstance(v, str) for v in raw), f"{label}는 문자열 목록이어야 합니다")
    return tuple(raw)


def _check_counts(counts: Any, ingredients: dict[int, Ingredient]) -> None:
    _require(isinstance(counts, dict), "counts 형식 오류")
    date_supported = sum(1 for i in ingredients.values() if i.status == "PARTIAL")
    guidance_only = sum(1 for i in ingredients.values() if i.status == "GUIDANCE_ONLY")
    expected = {"total": len(ingredients), "dateSupported": date_supported, "guidanceOnly": guidance_only}
    for key, value in expected.items():
        _require(counts.get(key) == value, f"counts.{key} 불일치: 표기 {counts.get(key)!r}, 실제 {value}")


def _require(condition: Any, message: str) -> None:
    if not condition:
        raise RulesetError(message)
