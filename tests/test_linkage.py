"""재구매 모델과 보관 모델을 한 화면에 나란히 보여 주는 연동 (linkage, app.py)."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from linkage import BASIS_MAX, compare_dates, find_standard_ingredient, storage_side  # noqa: E402
from mealfit_expiry import ItemInput, ReceiptInput, load_ruleset, predict_receipt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "repurchase_page.py")
SAMPLE = ROOT / "fixtures" / "mealfit_synthetic_usage_history_v1.csv"
DAY = date(2026, 12, 14)


@pytest.fixture(scope="module")
def ruleset():
    return load_ruleset()


def _side(ruleset, ingredient, location, basis="MIN"):
    return storage_side(ruleset, ingredient, ingredient, DAY, DAY, location, True, True, basis)


# --- 순수 함수 ---------------------------------------------------------------------------

def test_egg_fridge_matches_storage_model_and_is_not_late(ruleset):
    side = _side(ruleset, "달걀", "FRIDGE")
    assert side.linked and side.standard_name == "달걀"
    assert side.storage_date == date(2027, 1, 4)           # 구매일 + 21일(최소 기간)
    view = compare_dates(date(2026, 12, 19), side)          # EGG_01 소진일
    assert view.verdict == "OK"


def test_max_basis_uses_range_maximum(ruleset):
    assert _side(ruleset, "달걀", "FRIDGE", BASIS_MAX).storage_date == date(2027, 1, 18)


def test_depletion_after_storage_date_is_flagged_but_nothing_else_changes(ruleset):
    side = _side(ruleset, "달걀", "FRIDGE")
    view = compare_dates(date(2027, 1, 23), side)           # 하루 0.25개, 약 40일
    assert view.verdict == "LATE"
    assert "소진 전에 보관 기간이 지날 수 있음" in view.text
    assert compare_dates(date(2027, 1, 4), side).verdict == "OK"   # 같은 날이면 늦지 않다


def test_soy_only_has_a_date_at_room_temperature(ruleset):
    assert _side(ruleset, "간장", "PANTRY").storage_date == date(2029, 12, 14)
    fridge = _side(ruleset, "간장", "FRIDGE")
    assert fridge.linked and fridge.storage_date is None
    assert compare_dates(date(2026, 12, 19), fridge).text == fridge.result.message   # 사유를 그대로


def test_sugar_is_not_linked_and_storage_model_is_not_called(ruleset, monkeypatch):
    import linkage.combine as combine

    monkeypatch.setattr(combine, "predict_receipt", lambda *a, **k: pytest.fail("보관 모델을 부르면 안 된다"))
    side = _side(ruleset, "설탕", "PANTRY")
    assert not side.linked and side.result is None
    assert compare_dates(date(2026, 12, 19), side).verdict == "NOT_LINKED"


def test_unknown_location_returns_the_storage_models_request(ruleset):
    side = storage_side(ruleset, "달걀", "달걀", DAY, DAY, "UNKNOWN", None, None)
    assert side.storage_date is None and "보관 장소" in side.reason
    assert side.result.status.value == "NEEDS_INPUT"


def test_only_exact_standard_names_link(ruleset):
    assert find_standard_ingredient(ruleset, "달걀") == 13
    for near in ("계란", "유정란", "달걀 ", "간장류"):
        assert find_standard_ingredient(ruleset, near) is None


def test_no_depletion_date_is_not_compared(ruleset):
    assert compare_dates(None, _side(ruleset, "간장", "PANTRY")).verdict == "NO_DEPLETION"


def test_storage_result_equals_direct_model_call(ruleset):
    side = _side(ruleset, "달걀", "FRIDGE")
    direct = predict_receipt(ReceiptInput(
        items=(ItemInput("달걀", storage_location="FRIDGE", condition_confirmed=True,
                         storage_started_on_purchase=True, override_ingredient_id=13),),
        purchase_date=DAY.isoformat(), as_of=DAY.isoformat()), ruleset=ruleset)[0]
    assert side.result == direct


# --- 화면 ------------------------------------------------------------------------------

def _app(case_id=None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    if case_id:
        at.sidebar.selectbox[0].set_value(case_id).run()
    assert not at.exception, at.exception
    return at


def _choose(at, case_id, location="냉장"):
    at.selectbox(key=f"link_loc_{case_id}").set_value(location).run()
    at.selectbox(key=f"link_cond_{case_id}").set_value("해당함").run()
    at.selectbox(key=f"link_start_{case_id}").set_value("예 (구매 직후)").run()
    assert not at.exception, at.exception


def _metrics(at):
    return {m.label: m.value for m in at.metric}


def test_screen_defaults_to_unknown_location_not_fridge():
    at = _app()
    assert at.selectbox(key="link_loc_EGG_01").value == "모름"
    assert _metrics(at)["권장 보관 날짜 (보관 모델)"] == "—"
    assert any("보관 장소" in i.value for i in at.info)


def test_screen_egg_01_shows_both_models_side_by_side():
    at = _app("EGG_01")
    _choose(at, "EGG_01")
    m = _metrics(at)
    assert (m["예상 소진일"], m["권장 재구매일"]) == ("2026-12-19", "2026-12-16")
    assert (m["예상 소진일 (재구매 모델)"], m["권장 보관 날짜 (보관 모델)"]) == ("2026-12-19", "2027-01-04")
    assert any("보관 기간 안에" in s.value for s in at.success)
    assert not at.warning


def test_screen_warns_when_depletion_is_later_than_storage_date():
    key = sha256(SAMPLE.read_bytes()).hexdigest()
    at = _app("EGG_03")                                      # 하루 1개 사용
    at.text_input(key=f"stock-{key}-EGG_03").set_value("30").run()   # 재고 40개 → 약 40일
    _choose(at, "EGG_03")
    m = _metrics(at)
    assert m["예상 소진일"] == "2027-01-23"
    assert m["권장 재구매일"] == "2027-01-06"               # 연동이 권장 재구매일을 바꾸지 않는다
    assert [w.value for w in at.warning if "소진 전에 보관 기간이 지날 수 있음" in w.value]


def test_screen_soy_pantry_and_fridge():
    at = _app("SOY_01")
    _choose(at, "SOY_01", "실온")
    assert _metrics(at)["권장 보관 날짜 (보관 모델)"] == "2029-12-14"
    at.selectbox(key="link_loc_SOY_01").set_value("냉장").run()
    assert _metrics(at)["권장 보관 날짜 (보관 모델)"] == "—"
    assert any("냉장 보관 기준이 없습니다" in i.value for i in at.info)
    assert not at.exception


def test_screen_sugar_is_shown_without_link():
    at = _app("SUGAR_01")
    _choose(at, "SUGAR_01", "실온")
    assert any("표준 재료에 '설탕'" in i.value for i in at.info)
    assert _metrics(at)["권장 보관 날짜 (보관 모델)"] == "—"
