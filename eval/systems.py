"""평가에서 비교하는 시스템들.

| 이름 | 무엇을 비교하나 |
|---|---|
| mealfit           | 본 모델: 정규화 + 표준명·검증 별칭 완전 일치 + 조건 확인 판정 |
| mealfit-substring | 식별만 '가장 긴 표준명·별칭 부분 포함'으로 바꾼 변형 (판정 로직 동일) |
| mealfit-fuzzy     | 식별만 문자열 유사도(difflib ratio ≥ 0.6) 최근접으로 바꾼 변형 (판정 로직 동일) |
| legacy-stockin    | 기존 MEALFIT_DL_LLM 코드: 라벨 재료명 추출기(extended) + StorageRuleService.preview_stock_in |

변형 두 개는 식별 방식의 영향만 떼어 보기 위한 것이고, legacy-stockin은 기존 파이프라인 전체와 비교한다.
모든 시스템은 사용자 수정(override)을 지운 입력으로 채점한다(자동 판정만 채점, SDD 9.3).
"""
from __future__ import annotations

import difflib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from mealfit_expiry import ReceiptInput, Ruleset, predict_receipt, without_overrides
from mealfit_expiry.dates import DateFormatError, parse_iso_date
from mealfit_expiry.matcher import ExactAliasMatcher, MatchResult
from mealfit_expiry.models import IngredientRef, MatchMethod
from mealfit_expiry.normalize import compact, normalize_text

LEGACY_DIR = Path(__file__).resolve().parent / "baselines" / "legacy"


@dataclass(frozen=True)
class Prediction:
    """채점에 쓰는 공통 출력."""

    ingredient_id: int | None
    status: str
    date: str | None
    reason_code: str


@dataclass(frozen=True)
class System:
    name: str
    description: str
    predict: Callable[[ReceiptInput], list[Prediction]]


def _keys(ruleset: Ruleset) -> list[tuple[str, int]]:
    table = ruleset.table
    keys = {compact(normalize_text(i.name)): i.ingredient_id for i in table.ingredients.values()}
    for alias in ruleset.aliases.aliases:
        keys.setdefault(compact(normalize_text(alias.alias)), alias.ingredient_id)
    return sorted(keys.items())


class SubstringMatcher:
    """가장 긴 표준명·별칭이 원문 안에 포함되면 연결한다. 한 글자 이름(물·꿀)은 완전 일치일 때만."""

    name = "substring"

    def __init__(self, ruleset: Ruleset):
        self._ruleset = ruleset
        self._keys = _keys(ruleset)

    def match(self, normalized: str) -> MatchResult:
        key = compact(normalized)
        if not key:
            return MatchResult(None, MatchMethod.NONE)
        hits = [(k, i) for k, i in self._keys if (k == key) or (len(k) >= 2 and k in key)]
        if not hits:
            return MatchResult(None, MatchMethod.NONE)
        longest = max(len(k) for k, _ in hits)
        ids = sorted({i for k, i in hits if len(k) == longest})
        refs = tuple(self._ruleset.ingredient_ref(i) for i in ids)
        if len(refs) > 1:
            return MatchResult(None, MatchMethod.AMBIGUOUS, candidates=refs)
        return MatchResult(refs[0], MatchMethod.SUBSTRING)


class FuzzyMatcher:
    """문자열 유사도가 가장 높은 표준명·별칭(ratio ≥ cutoff)에 연결한다."""

    name = "fuzzy"

    def __init__(self, ruleset: Ruleset, cutoff: float = 0.6):
        self._ruleset = ruleset
        self._keys = _keys(ruleset)
        self.cutoff = cutoff

    def match(self, normalized: str) -> MatchResult:
        key = compact(normalized)
        if not key:
            return MatchResult(None, MatchMethod.NONE)
        scored = [(difflib.SequenceMatcher(None, key, k).ratio(), i) for k, i in self._keys]
        best = max(score for score, _ in scored)
        if best < self.cutoff:
            return MatchResult(None, MatchMethod.NONE)
        ids = sorted({i for score, i in scored if score == best})
        refs = tuple(self._ruleset.ingredient_ref(i) for i in ids)
        if len(refs) > 1:
            return MatchResult(None, MatchMethod.AMBIGUOUS, candidates=refs)
        return MatchResult(refs[0], MatchMethod.FUZZY)


def _engine_system(name: str, description: str, ruleset: Ruleset, matcher) -> System:
    def run(receipt: ReceiptInput) -> list[Prediction]:
        results = predict_receipt(without_overrides(receipt), ruleset=ruleset, matcher=matcher)
        return [Prediction(r.auto_ingredient.id if r.auto_ingredient else None, r.status.value, r.date, r.reason_code)
                for r in results]

    return System(name, description, run)


def _legacy_system(ruleset: Ruleset) -> System:
    """기존 코드 경로. 입력 의미를 바꾸지 않는 최소 어댑터만 둔다.

    - 식별: extract_label_candidates([{text: 원문, confidence: 1.0}], extended=True)의 후보 중
      59종 표준명에 해당하는 것이 정확히 1개일 때만 연결 (0개·2개 이상은 재료 확인 필요).
    - 표시 기한이 있으면 그 날짜 (기존 predict의 hasUserExpiry=True → 사용자 기한 우선과 같은 의미).
      기존 입고 폼의 날짜 입력이 형식을 검사하므로, 형식이 틀린 표시 기한은 입력 오류로 처리해 불리하지 않게 한다.
    - 그 외는 preview_stock_in(ingredientId, ingredientName, stockedOn=구매일, asOfDate, storageLocation).
      기존 입고 화면은 조건 확인·구매 직후 보관 여부를 입력받지 않으므로 해당 입력은 쓰지 않는다.
    - preview_stock_in의 422(입고일 오류)는 구매일이 없으면 입력 요청, 있으면 입력 오류로 옮긴다.
    """
    if str(LEGACY_DIR) not in sys.path:
        sys.path.insert(0, str(LEGACY_DIR))
    from mealfit_ai.errors import ServiceError  # noqa: PLC0415
    from mealfit_ai.services.label_ingredient_service import extract_label_candidates  # noqa: PLC0415
    from mealfit_ai.services.storage_rule_service import StorageRuleService  # noqa: PLC0415

    service = StorageRuleService({})
    if service.table["referenceVersion"] != ruleset.reference_version:
        raise RuntimeError("기존 코드의 기준표 버전이 본 모델과 다릅니다")
    name_to_id = {i.name: i.ingredient_id for i in ruleset.table.ingredients.values()}

    def identify(raw: str) -> int | None:
        names = [c["ingredientName"] for c in extract_label_candidates([{"text": raw, "confidence": 1.0}], extended=True)]
        ids = {name_to_id[n] for n in names if n in name_to_id}
        return ids.pop() if len(ids) == 1 else None

    def run(receipt: ReceiptInput) -> list[Prediction]:
        out = []
        for item in receipt.items:
            ingredient_id = identify(item.raw_text)
            if item.label_date is not None:
                try:
                    parse_iso_date(item.label_date)
                except DateFormatError:
                    out.append(Prediction(ingredient_id, "INVALID_INPUT", None, "LABEL_DATE_INVALID"))
                    continue
                out.append(Prediction(ingredient_id, "LABEL_DATE", item.label_date, "LABEL_DATE_PROVIDED"))
                continue
            if ingredient_id is None:
                out.append(Prediction(None, "NEEDS_INGREDIENT", None, "INGREDIENT_UNMATCHED"))
                continue
            body = dict(ingredientId=ingredient_id, ingredientName=ruleset.table.ingredients[ingredient_id].name,
                        stockedOn=receipt.purchase_date, asOfDate=receipt.as_of or receipt.purchase_date,
                        storageLocation=item.storage_location)
            try:
                result = service.preview_stock_in(body)
            except ServiceError:
                if receipt.purchase_date is None:
                    out.append(Prediction(ingredient_id, "NEEDS_INPUT", None, "PURCHASE_DATE_REQUIRED"))
                else:
                    out.append(Prediction(ingredient_id, "INVALID_INPUT", None, _purchase_error(receipt)))
                continue
            if result["predictable"]:
                out.append(Prediction(ingredient_id, "RECOMMENDED_DATE", result["recommendedDate"], "RULE_APPLIED"))
            elif ruleset.table.ingredients[ingredient_id].status == "GUIDANCE_ONLY":
                out.append(Prediction(ingredient_id, "GUIDANCE_ONLY", None, result["guidanceType"]))
            else:
                out.append(Prediction(ingredient_id, "NO_RULE_FOR_CONDITION", None, "NO_RULE_FOR_LOCATION"))
        return out

    return System("legacy-stockin", "기존: 라벨 재료명 추출 + StorageRuleService.preview_stock_in", run)


def _purchase_error(receipt: ReceiptInput) -> str:
    try:
        purchase = parse_iso_date(receipt.purchase_date)
    except DateFormatError:
        return "PURCHASE_DATE_INVALID"
    if receipt.as_of is not None and purchase > parse_iso_date(receipt.as_of):
        return "PURCHASE_DATE_IN_FUTURE"
    return "PURCHASE_DATE_INVALID"


def build_systems(ruleset: Ruleset) -> dict[str, System]:
    systems = [
        _engine_system("mealfit", "본 모델: 표준명·검증 별칭 완전 일치", ruleset, ExactAliasMatcher(ruleset.table, ruleset.aliases)),
        _engine_system("mealfit-substring", "변형: 식별만 최장 부분 포함", ruleset, SubstringMatcher(ruleset)),
        _engine_system("mealfit-fuzzy", "변형: 식별만 유사도 ≥ 0.6", ruleset, FuzzyMatcher(ruleset)),
        _legacy_system(ruleset),
    ]
    return {s.name: s for s in systems}


__all__ = ["FuzzyMatcher", "IngredientRef", "Prediction", "SubstringMatcher", "System", "build_systems"]
