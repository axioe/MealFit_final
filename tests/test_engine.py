import json

import pytest

from mealfit_expiry import (
    ItemInput,
    ReceiptInput,
    Status,
    load_ruleset,
    predict_item,
    predict_receipt,
    without_overrides,
)
from mealfit_expiry.__main__ import main as cli_main

OK = dict(storage_location="FRIDGE", condition_confirmed=True, storage_started_on_purchase=True)


@pytest.fixture(scope="module")
def ruleset():
    return load_ruleset()


def _one(ruleset, item, **kw):
    return predict_item(item, ruleset=ruleset, **kw)


def test_order_and_length_preserved(ruleset):
    texts = ["우유", "미등록", "유정란", "통감자", "들기름", ""]
    results = predict_receipt(ReceiptInput(items=[ItemInput(t) for t in texts]), ruleset=ruleset)
    assert [r.raw_text for r in results] == texts
    assert [r.line_no for r in results] == list(range(1, 7))


def test_row_isolation(ruleset):
    receipt = ReceiptInput(items=[
        ItemInput("유정란", **OK, label_date="2026-13-40"),
        ItemInput("유정란", storage_location="ROOM"),
        ItemInput("유정란", **OK),
        ItemInput("우유"),
    ], purchase_date="2026-12-01")
    statuses = [r.status for r in predict_receipt(receipt, ruleset=ruleset)]
    assert statuses == [Status.INVALID_INPUT, Status.INVALID_INPUT, Status.RECOMMENDED_DATE, Status.GUIDANCE_ONLY]


def test_bad_purchase_date_only_affects_rows_that_need_it(ruleset):
    receipt = ReceiptInput(items=[ItemInput("유정란", **OK), ItemInput("우유"),
                                  ItemInput("유정란", **OK, label_date="2026-12-18")], purchase_date="2026/12/01")
    r = predict_receipt(receipt, ruleset=ruleset)
    assert r[0].status is Status.INVALID_INPUT and r[0].reason_code == "PURCHASE_DATE_INVALID"
    assert r[1].status is Status.GUIDANCE_ONLY
    assert r[2].status is Status.LABEL_DATE


def test_deterministic(ruleset):
    receipt = ReceiptInput(items=[ItemInput("유정란 10구", **OK), ItemInput("우유")], purchase_date="2026-12-01")
    a = [r.to_dict() for r in predict_receipt(receipt, ruleset=ruleset)]
    b = [r.to_dict() for r in predict_receipt(receipt, ruleset=load_ruleset())]
    assert json.dumps(a, ensure_ascii=False, sort_keys=False) == json.dumps(b, ensure_ascii=False, sort_keys=False)


@pytest.mark.parametrize(
    ("kwargs", "purchase", "status", "reason", "missing"),
    [
        (dict(storage_location="FRIDGE"), "2026-12-01", Status.NEEDS_INPUT, "CONDITION_CONFIRMATION_REQUIRED",
         ("condition_confirmed",)),
        (dict(storage_location="FRIDGE", condition_confirmed=False), "2026-12-01", Status.NO_RULE_FOR_CONDITION,
         "CONDITION_NOT_MET", ()),
        (dict(storage_location="FRIDGE", condition_confirmed=True), "2026-12-01", Status.NEEDS_INPUT,
         "ANCHOR_DATE_REQUIRED", ("storage_started_on_purchase", "anchor_date")),
        (OK, None, Status.NEEDS_INPUT, "PURCHASE_DATE_REQUIRED", ("purchase_date",)),
        (dict(storage_location="PANTRY", condition_confirmed=True), "2026-12-01", Status.NO_RULE_FOR_CONDITION,
         "NO_RULE_FOR_LOCATION", ()),
    ],
)
def test_condition_and_anchor_requests(ruleset, kwargs, purchase, status, reason, missing):
    r = _one(ruleset, ItemInput("유정란", **kwargs), purchase_date=purchase)
    assert (r.status, r.reason_code) == (status, reason)
    assert r.missing_fields == missing
    assert r.date is None


def test_confirmation_request_shows_rule_conditions(ruleset):
    r = _one(ruleset, ItemInput("유정란", storage_location="FRIDGE"), purchase_date="2026-12-01")
    assert "껍질째 생달걀" in r.message
    assert "0~4°C 냉장 상태를 중단 없이 유지" in r.conditions


def test_user_anchor_date(ruleset):
    r = _one(ruleset, ItemInput("유정란", storage_location="FRIDGE", condition_confirmed=True,
                               storage_started_on_purchase=False, anchor_date="2026-12-03"),
             purchase_date="2026-12-01")
    assert r.status is Status.RECOMMENDED_DATE
    assert (r.rule.anchor_type, r.rule.anchor_date, r.date) == ("USER_ANCHOR_DATE", "2026-12-03", "2026-12-24")


@pytest.mark.parametrize(
    ("kwargs", "purchase", "as_of", "reason"),
    [
        (dict(storage_started_on_purchase=False, anchor_date="2026-11-30"), "2026-12-01", None, "ANCHOR_BEFORE_PURCHASE"),
        (dict(storage_started_on_purchase=False, anchor_date="2026-12-20"), "2026-12-01", "2026-12-14",
         "ANCHOR_DATE_IN_FUTURE"),
        (dict(storage_started_on_purchase=False, anchor_date="12/03"), "2026-12-01", None, "ANCHOR_DATE_INVALID"),
        (dict(storage_started_on_purchase=True, anchor_date="2026-12-03"), "2026-12-01", None, "ANCHOR_CONFLICT"),
        (dict(storage_started_on_purchase=True), "2026-12-20", "2026-12-14", "PURCHASE_DATE_IN_FUTURE"),
    ],
)
def test_anchor_errors(ruleset, kwargs, purchase, as_of, reason):
    item = ItemInput("유정란", storage_location="FRIDGE", condition_confirmed=True, **kwargs)
    r = _one(ruleset, item, purchase_date=purchase, as_of=as_of)
    assert (r.status, r.reason_code) == (Status.INVALID_INPUT, reason)


@pytest.mark.parametrize(
    ("item", "reason"),
    [
        (ItemInput("유정란", storage_location="냉장"), "STORAGE_LOCATION_INVALID"),
        (ItemInput("유정란", label_date="2026-12-18", label_date_kind="EXPIRY"), "LABEL_DATE_KIND_INVALID"),
        (ItemInput("유정란", condition_confirmed="yes"), "CONDITION_CONFIRMED_INVALID"),
        (ItemInput("유정란", override_ingredient_id=60), "OVERRIDE_INVALID"),
        (ItemInput("유정란", override_ingredient_id=True), "OVERRIDE_INVALID"),
        (ItemInput("유정란", label_date=""), "LABEL_DATE_INVALID"),
    ],
)
def test_invalid_inputs(ruleset, item, reason):
    r = _one(ruleset, item, purchase_date="2026-12-01")
    assert (r.status, r.reason_code) == (Status.INVALID_INPUT, reason)


def test_label_date_kind_message(ruleset):
    r = _one(ruleset, ItemInput("흰우유 1L", label_date="2026-12-18", label_date_kind="SELL_BY"))
    assert r.status is Status.LABEL_DATE and r.label_date_kind == "SELL_BY" and "유통기한" in r.message
    unknown = _one(ruleset, ItemInput("흰우유 1L", label_date="2026-12-18"))
    assert "날짜 종류" in unknown.message


def test_label_date_for_unidentified_item(ruleset):
    r = _one(ruleset, ItemInput("미등록 상품", label_date="2026-12-18"))
    assert r.status is Status.LABEL_DATE and r.auto_ingredient is None


def test_guidance_items_never_get_dates(ruleset):
    for name in ["깻잎", "두유", "우유", "들기름", "다진 마늘", "김가루", "간 생강", "물", "소금"]:
        r = _one(ruleset, ItemInput(name, **OK), purchase_date="2026-12-01")
        assert r.status is Status.GUIDANCE_ONLY and r.date is None, name


def test_every_date_rule_computes(ruleset):
    for ingredient in ruleset.table.ingredients.values():
        for rule in ingredient.rules:
            r = _one(ruleset, ItemInput(ingredient.name, storage_location=rule.storage_location,
                                        condition_confirmed=True, storage_started_on_purchase=True),
                     purchase_date="2026-12-01")
            assert r.status is Status.RECOMMENDED_DATE, (ingredient.name, rule.rule_id)
            assert r.rule.rule_id == rule.rule_id
            assert r.date == r.rule.min_date <= r.rule.max_date


def test_without_overrides(ruleset):
    receipt = ReceiptInput(items=[ItemInput("미등록", override_ingredient_id=13)])
    assert without_overrides(receipt).items[0].override_ingredient_id is None


def test_receipt_from_dict_and_text():
    receipt = ReceiptInput.from_dict({"purchase_date": "2026-12-01",
                                      "items": [{"raw_text": "유정란", "storage_location": "FRIDGE"}, "우유"]})
    assert receipt.items[1].raw_text == "우유"
    with pytest.raises(ValueError):
        ReceiptInput.from_dict({"items": [{"raw_text": "x", "foo": 1}]})
    assert [i.raw_text for i in ReceiptInput.from_text("유정란 10구\n\n 우유 1L \n").items] == ["유정란 10구", "우유 1L"]


def test_cli_predict(tmp_path):
    source = tmp_path / "in.json"
    source.write_text(json.dumps({"purchase_date": "2026-12-01", "items": [
        {"raw_text": "유정란 10구", **OK}]}, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "out.json"
    assert cli_main(["predict", "--input", str(source), "--output", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["results"][0]["date"] == "2026-12-22"
    assert data["results"][0]["status"] == "RECOMMENDED_DATE"
