"""PRD '기획자가 확인할 기대 결과' 7개 사례 (SDD 8장)."""
import pytest

from mealfit_expiry import ItemInput, ReceiptInput, Status, load_ruleset, predict_item, predict_receipt

VERSION = "storage-rules-20261202-v2"
EGG_FRIDGE = dict(storage_location="FRIDGE", condition_confirmed=True, storage_started_on_purchase=True)


@pytest.fixture(scope="module")
def ruleset():
    return load_ruleset()


def test_ac1_egg_recommended_date(ruleset):
    r = predict_item(ItemInput("유정란 10구", **EGG_FRIDGE), purchase_date="2026-12-01", ruleset=ruleset)
    assert r.auto_ingredient.name == "달걀"
    assert r.match_method == "ALIAS"
    assert r.status is Status.RECOMMENDED_DATE
    assert r.date == "2026-12-22"
    assert r.date_source == "STORAGE_RULE"
    rule = r.rule
    assert (rule.rule_id, rule.duration_min, rule.duration_max, rule.duration_unit) == ("refrigerated-raw-13", 21, 35, "Days")
    assert (rule.anchor_type, rule.anchor_date, rule.min_date, rule.max_date) == (
        "PURCHASE_DATE", "2026-12-01", "2026-12-22", "2027-01-05")
    assert "껍질째 생달걀 기준" in rule.conditions
    assert "0~4°C 냉장 상태를 중단 없이 유지" in rule.conditions
    assert {s.id for s in r.sources} == {"US_EGGS", "US_COLD"}
    assert r.reference_version == VERSION


def test_ac2_label_date_wins(ruleset):
    r = predict_item(ItemInput("유정란 10구", **EGG_FRIDGE, label_date="2026-12-18"),
                     purchase_date="2026-12-01", ruleset=ruleset)
    assert r.auto_ingredient.name == "달걀"
    assert r.status is Status.LABEL_DATE
    assert r.date == "2026-12-18"
    assert r.date_source == "PRODUCT_LABEL"
    assert r.rule is None


def test_ac3_milk_requires_label(ruleset):
    r = predict_item(ItemInput("우유 1L", storage_location="FRIDGE"), purchase_date="2026-12-01", ruleset=ruleset)
    assert r.auto_ingredient.name == "우유"
    assert r.status is Status.GUIDANCE_ONLY
    assert r.reason_code == "PRODUCT_LABEL"
    assert r.date is None
    assert "제품에 표시된 소비기한" in r.message


def test_ac4_perilla_oil_does_not_use_purchase_as_opening(ruleset):
    r = predict_item(ItemInput("들기름", storage_location="FRIDGE", condition_confirmed=True,
                               storage_started_on_purchase=True),
                     purchase_date="2026-12-01", ruleset=ruleset)
    assert r.auto_ingredient.name == "들기름"
    assert r.status is Status.GUIDANCE_ONLY
    assert r.reason_code == "OPENING_DATE_REQUIRED"
    assert r.date is None
    assert "개봉일" in r.message


def test_ac5a_egg_unknown_location(ruleset):
    r = predict_item(ItemInput("달걀", storage_location="UNKNOWN"), purchase_date="2026-12-01", ruleset=ruleset)
    assert r.status is Status.NEEDS_INPUT
    assert r.missing_fields == ("storage_location",)
    assert r.date is None


def test_ac5b_egg_freezer_has_no_rule(ruleset):
    r = predict_item(ItemInput("달걀", storage_location="FREEZER", condition_confirmed=True,
                               storage_started_on_purchase=True), purchase_date="2026-12-01", ruleset=ruleset)
    assert r.status is Status.NO_RULE_FOR_CONDITION
    assert r.reason_code == "NO_RULE_FOR_LOCATION"
    assert r.message.startswith("해당 조건 기준 없음")
    assert r.date is None


def test_ac6_unknown_item_then_user_override(ruleset):
    first = predict_receipt(ReceiptInput(items=[ItemInput("미등록 상품 A"), ItemInput("우유")],
                                         purchase_date="2026-12-01"), ruleset=ruleset)
    assert [r.status for r in first] == [Status.NEEDS_INGREDIENT, Status.GUIDANCE_ONLY]
    assert first[0].auto_ingredient is None

    edited = predict_receipt(ReceiptInput(items=[ItemInput("미등록 상품 A", override_ingredient_id=13), ItemInput("우유")],
                                          purchase_date="2026-12-01"), ruleset=ruleset)
    assert edited[0].auto_ingredient is None          # 자동 판정은 그대로 남는다
    assert edited[0].applied_ingredient.name == "달걀"
    assert edited[0].is_user_override is True
    assert edited[0].status is Status.NEEDS_INPUT      # 보관 장소 미입력
    assert edited[1].to_dict() == first[1].to_dict()   # 다른 행은 변하지 않는다

    completed = predict_item(ItemInput("미등록 상품 A", override_ingredient_id=13, **EGG_FRIDGE),
                             purchase_date="2026-12-01", ruleset=ruleset)
    assert completed.status is Status.RECOMMENDED_DATE and completed.date == "2026-12-22"
    assert completed.auto_ingredient is None and completed.is_user_override is True


def test_ac7_whole_potato_pantry_month_end(ruleset):
    r = predict_item(ItemInput("통감자", storage_location="PANTRY", condition_confirmed=True,
                               storage_started_on_purchase=True), purchase_date="2026-01-31", ruleset=ruleset)
    assert r.auto_ingredient.name == "감자"
    assert r.status is Status.RECOMMENDED_DATE
    assert r.date == "2026-02-28"
    assert (r.rule.rule_id, r.rule.duration_min, r.rule.duration_max, r.rule.duration_unit) == (
        "foodkeeper-297-4-pantry", 1, 2, "Months")
    assert r.rule.max_date == "2026-03-31"
