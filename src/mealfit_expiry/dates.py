"""날짜 파싱과 보관 기간 계산.

MEALFIT_DL_LLM의 StorageRuleService.period_dates를 순수 함수로 옮겼다(ASSETS 문서, Google Drive).
월·년은 고정 일수(30일·365일)로 바꾸지 않고 실제 달력과 말일·윤년을 적용한다. 주는 7일이다.
"""
from __future__ import annotations

import calendar
import re
from datetime import date, timedelta

_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class DateFormatError(ValueError):
    """YYYY-MM-DD 형식이 아니거나 존재하지 않는 날짜."""


def parse_iso_date(value: object) -> date:
    """YYYY-MM-DD만 허용한다. 2026-2-3, 2026/12/01, 2026-02-30, 빈 문자열은 거부한다."""
    if not isinstance(value, str) or not _ISO_DATE.match(value):
        raise DateFormatError(f"YYYY-MM-DD 형식이 아닙니다: {value!r}")
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise DateFormatError(f"존재하지 않는 날짜입니다: {value!r}") from error


def add_duration(anchor: date, value: int, unit: str) -> date:
    """기준일에 기간을 더한다. 해당 달에 없는 날짜는 그 달의 말일로 맞춘다."""
    if type(value) is not int or value < 0:
        raise ValueError(f"기간은 0 이상의 정수여야 합니다: {value!r}")
    if unit == "Days":
        return anchor + timedelta(days=value)
    if unit == "Weeks":
        return anchor + timedelta(days=7 * value)
    if unit == "Months":
        months = value
    elif unit == "Years":
        months = 12 * value
    else:
        raise ValueError(f"알 수 없는 기간 단위: {unit!r}")
    total = anchor.year * 12 + (anchor.month - 1) + months
    year, month_index = divmod(total, 12)
    month = month_index + 1
    return date(year, month, min(anchor.day, calendar.monthrange(year, month)[1]))


def period_dates(anchor: date, duration_min: int, duration_max: int, unit: str) -> tuple[date, date]:
    """공개 범위의 (최소 기간 적용일, 최대 기간 적용일). 권장 날짜는 첫 번째 값이다."""
    if duration_min > duration_max:
        raise ValueError(f"durationMin({duration_min}) > durationMax({duration_max})")
    return add_duration(anchor, duration_min, unit), add_duration(anchor, duration_max, unit)
