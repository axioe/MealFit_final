import json

import pytest

from eval.evaluate import DatasetError, Row, judge, load_rows, main, wilson
from eval.systems import FuzzyMatcher, Prediction, SubstringMatcher, build_systems
from mealfit_expiry import load_ruleset, normalize_text


@pytest.fixture(scope="module")
def ruleset():
    return load_ruleset()


def _row(gold, **kw):
    base = dict(receipt_id="R", split="test", origin="synthetic", purchase_date="2026-12-01", as_of=None,
                line_no=1, raw_text="x", input={}, gold=gold, note="", file="f")
    return Row(**{**base, **kw})


def test_judge_date_row():
    row = _row({"ingredient_id": 13, "status": "RECOMMENDED_DATE", "date": "2026-12-22", "reason_code": "RULE_APPLIED"})
    assert judge(row, Prediction(13, "RECOMMENDED_DATE", "2026-12-22", "RULE_APPLIED"))["final_ok"]
    wrong = judge(row, Prediction(13, "RECOMMENDED_DATE", "2026-12-23", "RULE_APPLIED"))
    assert not wrong["final_ok"] and wrong["wrong_date"]
    missed = judge(row, Prediction(None, "NEEDS_INGREDIENT", None, "INGREDIENT_UNMATCHED"))
    assert missed["missed_date"] and not missed["ingredient_ok"]


def test_judge_guidance_row_and_violation():
    row = _row({"ingredient_id": None, "status": "NEEDS_INGREDIENT", "date": None, "reason_code": "INGREDIENT_UNMATCHED"})
    assert judge(row, Prediction(None, "NEEDS_INGREDIENT", None, "INGREDIENT_UNMATCHED"))["final_ok"]
    bad = judge(row, Prediction(16, "RECOMMENDED_DATE", "2026-12-02", "RULE_APPLIED"))
    assert bad["date_violation"] and not bad["ingredient_ok"]


def test_wilson():
    assert wilson(0, 0) is None
    low, high = wilson(9, 10)
    assert 0.55 < low < 0.6 and 0.98 < high <= 1.0


def _write(tmp_path, rows):
    path = tmp_path / "d.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def _data(**kw):
    row = {"receipt_id": "R1", "split": "dev", "origin": "synthetic", "purchase_date": "2026-12-01", "as_of": None,
           "line_no": 1, "raw_text": "우유", "input": {"storage_location": "FRIDGE"},
           "gold": {"ingredient_id": 44, "status": "GUIDANCE_ONLY", "date": None, "reason_code": "PRODUCT_LABEL",
                    "date_allowed": False},
           "reference_version": "storage-rules-20261202-v2"}
    row.update(kw)
    return row


def test_split_leakage_detected(tmp_path, ruleset):
    path = _write(tmp_path, [_data(), _data(line_no=2, split="test")])
    with pytest.raises(DatasetError, match="영수증 단위 분리"):
        load_rows([path], ruleset)


def test_line_numbers_checked(tmp_path, ruleset):
    path = _write(tmp_path, [_data(line_no=2)])
    with pytest.raises(DatasetError, match="line_no"):
        load_rows([path], ruleset)


def test_gold_date_consistency_checked(tmp_path, ruleset):
    bad = _data()
    bad["gold"] = {**bad["gold"], "date": "2026-12-05"}
    with pytest.raises(DatasetError, match="날짜 상태"):
        load_rows([_write(tmp_path, [bad])], ruleset)


def test_reference_version_checked(tmp_path, ruleset):
    with pytest.raises(DatasetError, match="기준표 버전"):
        load_rows([_write(tmp_path, [_data(reference_version="v1")])], ruleset)


def test_shipped_dataset_loads(ruleset):
    rows = load_rows([__import__("pathlib").Path(__file__).resolve().parents[1] / "eval" / "data"], ruleset)
    assert {r.split for r in rows} == {"dev", "test"}
    assert all(r.origin == "synthetic" for r in rows)


def test_baseline_matchers(ruleset):
    sub, fuzzy = SubstringMatcher(ruleset), FuzzyMatcher(ruleset)
    assert sub.match(normalize_text("훈제연어 150g")).ingredient.name == "연어"
    assert sub.match(normalize_text("물티슈")).ingredient is None  # 한 글자 이름은 완전 일치만
    assert fuzzy.match(normalize_text("새송이버섯")).ingredient.name == "양송이버섯"


def test_legacy_system_runs(ruleset):
    from mealfit_expiry import ItemInput, ReceiptInput

    legacy = build_systems(ruleset)["legacy-stockin"]
    preds = legacy.predict(ReceiptInput(items=(ItemInput("달걀", storage_location="FRIDGE"), ItemInput("우유 1L")),
                                        purchase_date="2026-12-01", as_of="2026-12-01"))
    assert preds[0] == Prediction(13, "RECOMMENDED_DATE", "2026-12-22", "RULE_APPLIED")
    assert preds[1].status == "GUIDANCE_ONLY" and preds[1].ingredient_id == 44


def test_main_writes_report(tmp_path):
    assert main(["--out", str(tmp_path), "--name", "r", "--systems", "mealfit"]) == 0
    report = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert report["meta"]["has_real"] is False
    assert "합성" in (tmp_path / "r.md").read_text(encoding="utf-8")
