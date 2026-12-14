import copy
import json
import re
from pathlib import Path

import pytest

from mealfit_expiry.rules import (
    DATA_DIR,
    DEFAULT_TABLE,
    PINNED_TABLES,
    RulesetError,
    load_rule_table,
    parse_rule_table,
    sha256_bytes,
)

GUIDANCE_ONLY = {
    "깻잎": "CONDITION_SPECIFIC",
    "두유": "PRODUCT_LABEL",
    "우유": "PRODUCT_LABEL",
    "들기름": "OPENING_DATE_REQUIRED",
    "다진 마늘": "PRODUCT_LABEL",
    "김가루": "PRODUCT_LABEL",
    "간 생강": "PRODUCT_LABEL",
    "물": "NO_FIXED_PERIOD",
    "소금": "NO_FIXED_PERIOD",
}


@pytest.fixture(scope="module")
def table():
    return load_rule_table()


@pytest.fixture()
def raw_data():
    return json.loads((DATA_DIR / DEFAULT_TABLE).read_bytes().decode("utf-8-sig"))


def test_default_table_version_and_hash(table):
    version, sha = PINNED_TABLES[DEFAULT_TABLE]
    assert table.reference_version == version == "storage-rules-20261202-v2"
    assert table.sha256 == sha == sha256_bytes((DATA_DIR / DEFAULT_TABLE).read_bytes())
    assert table.selection_policy == "MINIMUM_OF_PUBLISHED_RANGE"


def test_coverage_is_50_date_and_9_guidance(table):
    assert len(table.ingredients) == 59
    assert sorted(table.ingredients) == list(range(1, 60))
    partial = [i for i in table.ingredients.values() if i.status == "PARTIAL"]
    guidance = {i.name: i.guidance.type for i in table.ingredients.values() if i.status == "GUIDANCE_ONLY"}
    assert len(partial) == 50
    assert guidance == GUIDANCE_ONLY
    assert all(i.rules for i in partial)


def test_one_rule_per_location(table):
    for ingredient in table.ingredients.values():
        locations = [r.storage_location for r in ingredient.rules]
        assert len(locations) == len(set(locations)), ingredient.name


def test_acceptance_rules_present(table):
    egg = table.by_name("달걀")
    rule = egg.rule_for("FRIDGE")
    assert (rule.rule_id, rule.duration_min, rule.duration_max, rule.duration_unit) == (
        "refrigerated-raw-13", 21, 35, "Days")
    assert rule.state_label == "껍질째 생달걀"
    assert egg.rule_for("FREEZER") is None
    assert egg.rule_for("PANTRY") is None

    potato = table.by_name("감자")
    rule = potato.rule_for("PANTRY")
    assert (rule.rule_id, rule.duration_min, rule.duration_max, rule.duration_unit) == (
        "foodkeeper-297-4-pantry", 1, 2, "Months")

    assert table.by_name("우유").guidance.type == "PRODUCT_LABEL"
    assert table.by_name("들기름").guidance.type == "OPENING_DATE_REQUIRED"


def test_all_rule_sources_resolve(table):
    for ingredient in table.ingredients.values():
        for rule in ingredient.rules:
            assert rule.source_ids
            assert all(s in table.sources for s in rule.source_ids)


# --- 손상·변경 감지 -------------------------------------------------------

def test_tampered_bytes_fail_hash_check(tmp_path):
    raw = (DATA_DIR / DEFAULT_TABLE).read_bytes()
    tampered = tmp_path / DEFAULT_TABLE
    tampered.write_bytes(raw.replace(b'"durationMin": 21', b'"durationMin": 20', 1))
    with pytest.raises(RulesetError, match="SHA-256"):
        load_rule_table(tampered, expected_sha256=PINNED_TABLES[DEFAULT_TABLE][1])


def test_crlf_conversion_is_detected(tmp_path):
    """Windows 줄바꿈 변환으로 바이트가 바뀌면 다른 기준표로 취급한다."""
    raw = (DATA_DIR / DEFAULT_TABLE).read_bytes()
    converted = tmp_path / DEFAULT_TABLE
    converted.write_bytes(raw.replace(b"\n", b"\r\n"))
    with pytest.raises(RulesetError, match="SHA-256"):
        load_rule_table(converted, expected_sha256=PINNED_TABLES[DEFAULT_TABLE][1])


def test_unpinned_path_requires_explicit_hash(tmp_path):
    copy_path = tmp_path / "custom.json"
    copy_path.write_bytes((DATA_DIR / DEFAULT_TABLE).read_bytes())
    with pytest.raises(RulesetError, match="expected_sha256"):
        load_rule_table(copy_path)
    table = load_rule_table(copy_path, expected_sha256=PINNED_TABLES[DEFAULT_TABLE][1])
    assert table.reference_version == "storage-rules-20261202-v2"


def _first(data, name):
    return next(i for i in data["ingredients"] if i["ingredientName"] == name)


def _expect_error(data, pattern):
    with pytest.raises(RulesetError, match=pattern):
        parse_rule_table(data)


def test_parse_accepts_original(raw_data):
    assert parse_rule_table(raw_data).reference_version == "storage-rules-20261202-v2"


def test_rejects_duplicate_location(raw_data):
    egg = _first(raw_data, "달걀")
    egg["rules"].append(dict(copy.deepcopy(egg["rules"][0]), ruleId="dup-egg"))
    _expect_error(raw_data, "같은 보관 장소")


def test_rejects_guidance_only_with_rules(raw_data):
    milk = _first(raw_data, "우유")
    milk["rules"] = [dict(copy.deepcopy(_first(raw_data, "달걀")["rules"][0]), ruleId="milk-x")]
    _expect_error(raw_data, "GUIDANCE_ONLY")


@pytest.mark.parametrize(
    ("field", "value", "pattern"),
    [
        ("durationMin", 0, "기간"),
        ("durationMin", 40, "기간"),
        ("durationMax", 35.0, "기간"),
        ("durationUnit", "Hours", "durationUnit"),
        ("storageLocation", "ROOM", "storageLocation"),
        ("periodAnchor", "OPENED_ON", "periodAnchor"),
        ("isOpened", True, "개봉 후"),
        ("sourceIds", [], "근거 출처"),
        ("sourceIds", ["NOPE"], "존재하지 않는 출처"),
        ("stateLabel", "", "stateLabel"),
    ],
)
def test_rejects_bad_rule_field(raw_data, field, value, pattern):
    _first(raw_data, "달걀")["rules"][0][field] = value
    _expect_error(raw_data, pattern)


def test_rejects_wrong_ingredient_count(raw_data):
    raw_data["ingredients"].pop()
    _expect_error(raw_data, "59")


def test_rejects_duplicate_name(raw_data):
    _first(raw_data, "감자")["ingredientName"] = "달걀"
    _expect_error(raw_data, "중복 ingredientName")


def test_rejects_count_mismatch(raw_data):
    raw_data["counts"]["dateSupported"] = 51
    _expect_error(raw_data, "counts.dateSupported")


def test_rejects_unknown_guidance_type(raw_data):
    _first(raw_data, "우유")["guidance"]["type"] = "SOMETHING"
    _expect_error(raw_data, "guidance.type")


def test_rejects_other_selection_policy(raw_data):
    raw_data["selectionPolicy"] = "MEDIAN"
    _expect_error(raw_data, "selectionPolicy")


def test_core_never_reads_today():
    """결정성: 코어 패키지는 오늘 날짜를 직접 읽지 않는다(SDD 2장)."""
    src = Path(__file__).resolve().parents[1] / "src" / "mealfit_expiry"
    pattern = re.compile(r"\b(date|datetime)\.(today|now|utcnow)\s*\(")
    offenders = [p.name for p in src.rglob("*.py") if pattern.search(p.read_text(encoding="utf-8"))]
    assert offenders == []
