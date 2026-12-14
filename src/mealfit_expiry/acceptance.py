"""PRD '기획자가 확인할 기대 결과' 7개 사례를 명령 한 줄로 재현한다.

    python -m mealfit_expiry acceptance

기획자가 pytest 없이 인수 사례를 확인하는 용도다. 같은 사례를 tests/test_acceptance.py도 검사한다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from mealfit_expiry.engine import Ruleset, predict_receipt
from mealfit_expiry.models import ItemInput, ItemResult, ReceiptInput

EGG = dict(storage_location="FRIDGE", condition_confirmed=True, storage_started_on_purchase=True)


@dataclass(frozen=True)
class Check:
    description: str
    test: Callable[[list[ItemResult]], bool]


@dataclass(frozen=True)
class Case:
    case_id: str
    title: str
    receipt: ReceiptInput
    expected: str
    checks: tuple[Check, ...]


def _auto(results, i=0):
    return results[i].auto_ingredient.name if results[i].auto_ingredient else None


CASES: tuple[Case, ...] = (
    Case("AC1", "유정란 10구 / 2026-12-01 구입 직후 냉장",
         ReceiptInput(items=(ItemInput("유정란 10구", **EGG),), purchase_date="2026-12-01"),
         "달걀 · 권장 2026-12-22 · 21~35일",
         (Check("자동 표준명 달걀", lambda r: _auto(r) == "달걀"),
          Check("권장 날짜 2026-12-22", lambda r: (r[0].status.value, r[0].date) == ("RECOMMENDED_DATE", "2026-12-22")),
          Check("범위 21~35일", lambda r: (r[0].rule.duration_min, r[0].rule.duration_max, r[0].rule.duration_unit)
                == (21, 35, "Days")))),
    Case("AC2", "같은 유정란 / 표시 기한 2026-12-18 입력",
         ReceiptInput(items=(ItemInput("유정란 10구", **EGG, label_date="2026-12-18"),), purchase_date="2026-12-01"),
         "제품 표시 2026-12-18 (계산 날짜로 덮어쓰지 않음)",
         (Check("제품 표시 2026-12-18", lambda r: (r[0].status.value, r[0].date, r[0].date_source)
                == ("LABEL_DATE", "2026-12-18", "PRODUCT_LABEL")),
          Check("계산 규칙 미적용", lambda r: r[0].rule is None))),
    Case("AC3", "우유 1L / 냉장 / 표시 기한 미입력",
         ReceiptInput(items=(ItemInput("우유 1L", storage_location="FRIDGE"),), purchase_date="2026-12-01"),
         "우유 · 날짜 없음 · 제품 표시 기한 확인 안내",
         (Check("자동 표준명 우유", lambda r: _auto(r) == "우유"),
          Check("날짜 없이 안내", lambda r: (r[0].status.value, r[0].date, r[0].reason_code)
                == ("GUIDANCE_ONLY", None, "PRODUCT_LABEL")))),
    Case("AC4", "들기름 / 개봉일 미확인",
         ReceiptInput(items=(ItemInput("들기름", **EGG),), purchase_date="2026-12-01"),
         "날짜 없음 · 개봉일 확인 후 직접 입력 안내 (구매일을 개봉일로 쓰지 않음)",
         (Check("날짜 없이 개봉일 안내", lambda r: (r[0].status.value, r[0].date, r[0].reason_code)
                == ("GUIDANCE_ONLY", None, "OPENING_DATE_REQUIRED")),)),
    Case("AC5", "달걀 / 보관 장소 모름, 냉동",
         ReceiptInput(items=(ItemInput("달걀"), ItemInput("달걀", storage_location="FREEZER", condition_confirmed=True,
                                                          storage_started_on_purchase=True)),
                      purchase_date="2026-12-01"),
         "모름 → 보관 장소 요청 · 냉동 → 해당 조건 기준 없음, 날짜 없음",
         (Check("모름: 보관 장소 요청", lambda r: (r[0].status.value, r[0].missing_fields)
                == ("NEEDS_INPUT", ("storage_location",))),
          Check("냉동: 해당 조건 기준 없음", lambda r: (r[1].status.value, r[1].date) == ("NO_RULE_FOR_CONDITION", None)))),
    Case("AC6", "미등록 상품 A와 우유 → 1행을 달걀로 수정",
         ReceiptInput(items=(ItemInput("미등록 상품 A", override_ingredient_id=13), ItemInput("우유")),
                      purchase_date="2026-12-01"),
         "1행 자동 판정 '재료 확인 필요' 유지, 수정 결과 달걀·사용자 수정 · 2행 우유 안내",
         (Check("1행 자동 표준명 없음", lambda r: r[0].auto_ingredient is None),
          Check("1행 적용 달걀·사용자 수정", lambda r: r[0].applied_ingredient.name == "달걀" and r[0].is_user_override),
          Check("2행 우유 안내", lambda r: (r[1].status.value, r[1].reason_code) == ("GUIDANCE_ONLY", "PRODUCT_LABEL")))),
    Case("AC7", "통감자 / 2026-01-31 구입 직후 실온",
         ReceiptInput(items=(ItemInput("통감자", storage_location="PANTRY", condition_confirmed=True,
                                       storage_started_on_purchase=True),), purchase_date="2026-01-31"),
         "감자 · 권장 2026-02-28 · 1~2개월",
         (Check("자동 표준명 감자", lambda r: _auto(r) == "감자"),
          Check("권장 날짜 2026-02-28", lambda r: (r[0].status.value, r[0].date) == ("RECOMMENDED_DATE", "2026-02-28")),
          Check("범위 1~2개월", lambda r: (r[0].rule.duration_min, r[0].rule.duration_max, r[0].rule.duration_unit)
                == (1, 2, "Months")))),
)


@dataclass(frozen=True)
class CaseResult:
    case: Case
    passed: bool
    failed_checks: tuple[str, ...]
    actual: str


def run_acceptance(ruleset: Ruleset) -> list[CaseResult]:
    out = []
    for case in CASES:
        results = predict_receipt(case.receipt, ruleset=ruleset)
        failed = []
        for check in case.checks:
            try:
                ok = check.test(results)
            except Exception:  # noqa: BLE001 - 실패한 검사로 보고한다
                ok = False
            if not ok:
                failed.append(check.description)
        actual = " | ".join(_summary(r) for r in results)
        out.append(CaseResult(case, not failed, tuple(failed), actual))
    return out


def _summary(result: ItemResult) -> str:
    name = result.applied_ingredient.name if result.applied_ingredient else "재료 확인 필요"
    detail = result.date or result.reason_code
    override = " (사용자 수정)" if result.is_user_override else ""
    return f"{name}{override} · {result.status.value} · {detail}"
