from datetime import date

import pytest

from mealfit_expiry import load_rule_table
from mealfit_expiry.dates import DateFormatError, add_duration, parse_iso_date, period_dates


@pytest.mark.parametrize(
    ("anchor", "value", "unit", "expected"),
    [
        # PRD 인수 사례
        (date(2026, 12, 1), 21, "Days", date(2026, 12, 22)),   # 달걀 최소
        (date(2026, 12, 1), 35, "Days", date(2027, 1, 5)),     # 달걀 최대(연도 넘김)
        (date(2026, 1, 31), 1, "Months", date(2026, 2, 28)),   # 통감자 실온 최소(말일 보정)
        (date(2026, 1, 31), 2, "Months", date(2026, 3, 31)),
        # 말일·윤년
        (date(2024, 1, 31), 1, "Months", date(2024, 2, 29)),
        (date(2026, 3, 31), 1, "Months", date(2026, 4, 30)),
        (date(2026, 8, 31), 6, "Months", date(2027, 2, 28)),
        (date(2026, 11, 15), 2, "Months", date(2027, 1, 15)),
        (date(2024, 2, 29), 1, "Years", date(2025, 2, 28)),
        (date(2024, 2, 29), 4, "Years", date(2028, 2, 29)),
        (date(2026, 12, 14), 2, "Years", date(2028, 12, 14)),
        # 주 = 7일
        (date(2026, 12, 28), 1, "Weeks", date(2027, 1, 4)),
        (date(2026, 12, 1), 3, "Weeks", date(2026, 12, 22)),
        (date(2026, 12, 1), 0, "Days", date(2026, 12, 1)),
    ],
)
def test_add_duration(anchor, value, unit, expected):
    assert add_duration(anchor, value, unit) == expected


def test_period_dates_returns_min_then_max():
    assert period_dates(date(2026, 12, 1), 21, 35, "Days") == (date(2026, 12, 22), date(2027, 1, 5))


def test_period_dates_rejects_inverted_range():
    with pytest.raises(ValueError):
        period_dates(date(2026, 12, 1), 5, 3, "Days")


@pytest.mark.parametrize("unit", ["days", "Hours", "", None])
def test_add_duration_rejects_unknown_unit(unit):
    with pytest.raises(ValueError):
        add_duration(date(2026, 12, 1), 1, unit)


@pytest.mark.parametrize("value", [-1, 1.5, True, "3"])
def test_add_duration_rejects_bad_value(value):
    with pytest.raises(ValueError):
        add_duration(date(2026, 12, 1), value, "Days")


@pytest.mark.parametrize(
    "anchor",
    [date(2024, 1, 31), date(2024, 2, 29), date(2026, 1, 31), date(2026, 12, 31), date(2026, 6, 30)],
)
def test_every_rule_in_table_yields_ordered_range(anchor):
    table = load_rule_table()
    for ingredient in table.ingredients.values():
        for rule in ingredient.rules:
            low, high = period_dates(anchor, rule.duration_min, rule.duration_max, rule.duration_unit)
            assert anchor < low <= high, rule.rule_id


def test_parse_iso_date_accepts_strict_format():
    assert parse_iso_date("2026-12-01") == date(2026, 12, 1)
    assert parse_iso_date("2024-02-29") == date(2024, 2, 29)


@pytest.mark.parametrize(
    "value",
    ["", " 2026-12-01", "2026-2-3", "2026/12/01", "20261201", "2026-02-30", "2025-02-29", "2026-13-01", None, 20261201],
)
def test_parse_iso_date_rejects(value):
    with pytest.raises(DateFormatError):
        parse_iso_date(value)
