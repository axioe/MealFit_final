"""인도용 도구: 인수 사례 재현 명령, 정답 CSV 변환기."""
import csv
import json
from pathlib import Path

import pytest

from eval.evaluate import main as evaluate_main
from eval.import_csv import COLUMNS, ImportError_, convert
from eval.import_csv import main as import_main
from mealfit_expiry import load_ruleset
from mealfit_expiry.__main__ import main as cli_main
from mealfit_expiry.acceptance import CASES, run_acceptance

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "eval" / "templates" / "real_receipts_template.csv"


@pytest.fixture(scope="module")
def ruleset():
    return load_ruleset()


def test_acceptance_runner_all_pass(ruleset):
    results = run_acceptance(ruleset)
    assert [r.case.case_id for r in results] == [f"AC{i}" for i in range(1, 8)]
    assert all(r.passed for r in results), [(r.case.case_id, r.failed_checks) for r in results if not r.passed]


def test_acceptance_runner_reports_failure(ruleset, monkeypatch):
    import mealfit_expiry.acceptance as acceptance

    broken = acceptance.Case("X", "깨진 사례", CASES[0].receipt, "", (acceptance.Check("항상 실패", lambda r: False),))
    monkeypatch.setattr(acceptance, "CASES", (broken,))
    [result] = acceptance.run_acceptance(ruleset)
    assert not result.passed and result.failed_checks == ("항상 실패",)


def test_acceptance_cli_exit_code(capsys):
    assert cli_main(["acceptance"]) == 0
    assert "7/7 통과" in capsys.readouterr().out


def _rows(**overrides):
    with TEMPLATE.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row.update(overrides)
    return rows


def test_template_converts(ruleset):
    converted = convert(_rows(), ruleset)
    assert len(converted) == 5
    first = converted[0]
    assert (first["split"], first["origin"], first["gold"]["ingredient_id"], first["gold"]["date"]) == (
        "test", "real", 13, "2026-12-22")
    assert first["input"] == {"storage_location": "FRIDGE", "condition_confirmed": True,
                              "storage_started_on_purchase": True}
    assert converted[1]["input"]["label_date_kind"] == "SELL_BY"
    assert converted[2]["gold"]["reason_code"] == "OPENING_DATE_REQUIRED"   # 기준표에서 채움
    assert converted[3]["gold"]["ingredient_id"] is None


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("보관장소", "베란다", "보관장소"),
        ("정답표준명", "계란후라이", "59종"),
        ("정답날짜", "12월 22일", "YYYY-MM-DD"),
        ("구분", "운영", "구분"),
    ],
)
def test_bad_values_report_row(ruleset, column, value, message):
    rows = _rows()
    rows[0][column] = value
    with pytest.raises(ImportError_, match=rf"2행.*{message}"):
        convert(rows, ruleset)


def test_reason_required_for_input_states(ruleset):
    rows = _rows()
    rows[4]["정답사유"] = ""
    with pytest.raises(ImportError_, match="정답사유"):
        convert(rows, ruleset)


def test_missing_column(ruleset):
    rows = [{k: v for k, v in r.items() if k != "원문"} for r in _rows()]
    with pytest.raises(ImportError_, match="필수 열"):
        convert(rows, ruleset)


def test_import_then_evaluate_real_bucket(tmp_path):
    data_dir = tmp_path / "data"
    out = data_dir / "test" / "real.jsonl"
    assert import_main([str(TEMPLATE), "--out", str(out)]) == 0
    assert evaluate_main(["--data", str(data_dir), "--out", str(tmp_path / "r"), "--name", "x",
                          "--systems", "mealfit"]) == 0
    report = json.loads((tmp_path / "r" / "x.json").read_text(encoding="utf-8"))
    assert report["meta"]["has_real"] is True
    assert set(report["systems"]["mealfit"]["buckets"]) == {"test/real"}
    assert "미측정" not in (tmp_path / "r" / "x.md").read_text(encoding="utf-8")


def test_import_rejects_split_leak(tmp_path):
    rows = _rows()
    rows[1]["구분"] = "개발"
    source = tmp_path / "bad.csv"
    with source.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    out = tmp_path / "out.jsonl"
    assert import_main([str(source), "--out", str(out)]) == 1
    assert not out.exists()
