"""화면 = 함수 결과 패리티와 화면 흐름 (SDD 6.3, 8장).

PRD 인수 사례 입력을 화면 위젯으로 넣고 '예측하기'를 누른 뒤, 세션에 저장된 결과가
테스트에서 따로 만든 ReceiptInput으로 predict_receipt()를 부른 결과와 같은지 비교한다.
"""
from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from mealfit_expiry import ItemInput, ReceiptInput, load_ruleset, predict_receipt, without_overrides  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
AS_OF = "2026-12-14"
LOC = {"UNKNOWN": "모름", "FRIDGE": "냉장", "FREEZER": "냉동", "PANTRY": "실온"}
COND = {None: "미확인", True: "해당함", False: "해당 안 함"}
START = {None: "미확인", True: "예 (구매 직후)", False: "아니오"}
KIND = {"UNKNOWN": "모름", "USE_BY": "소비기한", "SELL_BY": "유통기한", "BEST_BEFORE": "품질유지기한"}


@pytest.fixture(scope="module")
def ruleset():
    return load_ruleset()


def _key(index: int, raw: str) -> str:
    return f"{index}-{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:8]}"


def _start(text: str, purchase: str | None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["as_of"] = AS_OF
    at.run()
    at.text_area(key="receipt_text").input(text).run()
    if purchase:
        at.date_input(key="purchase_date").set_value(date.fromisoformat(purchase)).run()
    return at


def _fill(at: AppTest, items: list[ItemInput], ruleset) -> None:
    names = {i.ingredient_id: f"{i.ingredient_id}. {i.name}" for i in ruleset.table.ingredients.values()}
    for index, item in enumerate(items):
        k = _key(index, item.raw_text)
        at.selectbox(key=f"loc_{k}").set_value(LOC[item.storage_location])
        at.selectbox(key=f"cond_{k}").set_value(COND[item.condition_confirmed])
        at.selectbox(key=f"start_{k}").set_value(START[item.storage_started_on_purchase])
        at.selectbox(key=f"kind_{k}").set_value(KIND[item.label_date_kind])
        at.selectbox(key=f"ovr_{k}").set_value(
            names[item.override_ingredient_id] if item.override_ingredient_id else "자동")
        if item.anchor_date:
            at.date_input(key=f"anchor_{k}").set_value(date.fromisoformat(item.anchor_date))
        if item.label_date:
            at.date_input(key=f"label_{k}").set_value(date.fromisoformat(item.label_date))
    at.run()


def _predict(at: AppTest) -> list[dict]:
    at.button(key="predict").click().run()
    assert not at.exception, at.exception
    return at.session_state["results"]


EGG = dict(storage_location="FRIDGE", condition_confirmed=True, storage_started_on_purchase=True)
CASES = {
    "AC1": ("2026-12-01", [ItemInput("유정란 10구", **EGG)]),
    "AC2": ("2026-12-01", [ItemInput("유정란 10구", **EGG, label_date="2026-12-18")]),
    "AC3": ("2026-12-01", [ItemInput("우유 1L", storage_location="FRIDGE")]),
    "AC4": ("2026-12-01", [ItemInput("들기름", **EGG)]),
    "AC5": ("2026-12-01", [ItemInput("달걀"), ItemInput("달걀 1판", storage_location="FREEZER")]),
    "AC6": ("2026-12-01", [ItemInput("미등록 상품 A", override_ingredient_id=13), ItemInput("우유")]),
    "AC7": ("2026-01-31", [ItemInput("통감자", storage_location="PANTRY", condition_confirmed=True,
                                     storage_started_on_purchase=True)]),
    "mixed": (None, [ItemInput("흰우유 900ml", label_date="2026-12-18", label_date_kind="SELL_BY"),
                     ItemInput("닭가슴살 1kg", storage_location="FRIDGE", condition_confirmed=True,
                               storage_started_on_purchase=False, anchor_date="2026-12-09"),
                     ItemInput("훈제연어 150g", storage_location="FRIDGE")]),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_screen_matches_model(case, ruleset):
    purchase, items = CASES[case]
    at = _start("\n".join(i.raw_text for i in items), purchase)
    _fill(at, items, ruleset)
    screen = _predict(at)
    expected = predict_receipt(ReceiptInput(items=tuple(items), purchase_date=purchase, as_of=AS_OF), ruleset=ruleset)
    assert screen == [r.to_dict() for r in expected]
    # 첫 자동 판정 = 사용자 수정을 지운 입력의 결과
    auto = predict_receipt(without_overrides(ReceiptInput(items=tuple(items), purchase_date=purchase, as_of=AS_OF)),
                           ruleset=ruleset)
    assert at.session_state["auto_first"] == [r.to_dict() for r in auto]


def test_acceptance_values_on_screen(ruleset):
    purchase, items = CASES["AC1"]
    at = _start(items[0].raw_text, purchase)
    _fill(at, items, ruleset)
    result = _predict(at)[0]
    assert (result["status"], result["date"]) == ("RECOMMENDED_DATE", "2026-12-22")
    table = at.dataframe[0].value
    assert table.iloc[0]["날짜 또는 안내"].startswith("2026-12-22 (권장 · 21~35일")
    assert any("소비기한이나 식품의 안전성을 보장하지 않습니다" in i.value for i in at.info)


def test_override_flow_keeps_first_auto_result(ruleset):
    """AC6 화면 흐름: 첫 예측 → 1행을 달걀로 수정 → 직전 결과 경고 → 재계산."""
    at = _start("미등록 상품 A\n우유", "2026-12-01")
    first = _predict(at)
    assert [r["status"] for r in first] == ["NEEDS_INGREDIENT", "GUIDANCE_ONLY"]

    k = _key(0, "미등록 상품 A")
    at.selectbox(key=f"ovr_{k}").set_value("13. 달걀").run()
    assert any("직전 결과" in w.value for w in at.warning)        # 재계산 전 경고
    assert at.session_state["results"] == first                  # 결과는 그대로

    at.selectbox(key=f"loc_{k}").set_value("냉장")
    at.selectbox(key=f"cond_{k}").set_value("해당함")
    at.selectbox(key=f"start_{k}").set_value("예 (구매 직후)")
    edited = _predict(at)
    assert not at.warning
    assert edited[0]["is_user_override"] is True
    assert edited[0]["applied_ingredient"]["name"] == "달걀"
    assert (edited[0]["status"], edited[0]["date"]) == ("RECOMMENDED_DATE", "2026-12-22")
    assert edited[0]["auto_ingredient"] is None
    assert edited[1] == first[1]

    table = at.dataframe[0].value
    assert table.iloc[0]["첫 자동 판정"] == "재료 확인 필요"      # 첫 자동 판정은 남는다
    assert table.iloc[0]["수정"] == "사용자 수정"


def test_changing_receipt_resets_results(ruleset):
    at = _start("우유", "2026-12-01")
    _predict(at)
    at.text_area(key="receipt_text").input("우유\n들기름").run()
    assert "results" not in at.session_state
    assert "auto_first" not in at.session_state


def test_condition_hint_shown_before_prediction(ruleset):
    at = _start("유정란 10구", "2026-12-01")
    at.selectbox(key=f"loc_{_key(0, '유정란 10구')}").set_value("냉장").run()
    texts = [m.value for m in at.markdown]
    assert "- 껍질째 생달걀 기준" in texts
    assert "- 0~4°C 냉장 상태를 중단 없이 유지" in texts
    assert "results" not in at.session_state           # 안내만 보이고 예측은 아직 하지 않음


def test_empty_and_example(ruleset):
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["as_of"] = AS_OF
    at.run()
    assert not at.exception
    assert any("붙여넣으면" in i.value for i in at.info)
    at.button(key="example").click().run()
    assert at.text_area(key="receipt_text").value.startswith("유정란 10구")
    results = _predict(at)
    assert len(results) == 5
