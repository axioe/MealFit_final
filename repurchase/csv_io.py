import csv
from collections import defaultdict
from collections.abc import Iterable
from datetime import date
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
from typing import TextIO

from .types import Case, Event, InputError, Prediction


INPUT_FIELDS = (
    "case_id", "user_id", "ingredient", "unit", "record_type", "date", "receipt_name",
    "period_start", "stock_before_qty", "purchase_qty", "usage_qty", "lead_days",
    "reported_pack_days",
)
OUTPUT_FIELDS = (
    "case_id", "basis", "observed_days", "observed_usage_qty", "stock_qty",
    "daily_usage_qty", "depletion_date", "recommended_buy_date", "interval_buy_date",
)
RECORD_TYPES = {"OBSERVED_DAY", "COMPLETE_CYCLE", "PURCHASE_ONLY", "PREDICT"}
UNITS = {"달걀": "개", "간장": "mL", "설탕": "g"}


def parse_quantity(raw: str) -> Decimal | None:
    raw = raw.strip()
    if not raw:
        return None
    try:
        quantity = Decimal(raw)
    except InvalidOperation:
        raise ValueError("0 이상의 유한한 숫자를 입력하세요.") from None
    if not quantity.is_finite() or quantity < 0:
        raise ValueError("0 이상의 유한한 숫자를 입력하세요.")
    return quantity


def _iso_date(raw: str) -> date:
    parsed = date.fromisoformat(raw)
    if raw != parsed.isoformat():
        raise ValueError(raw)
    return parsed


def _parse_event(row: dict[str, str], line: int) -> Event:
    def error(field: str, message: str) -> InputError:
        return InputError(f"{line}행 [{row['case_id'] or '?'}] {field}: {message}")

    for field in ("case_id", "user_id", "ingredient", "record_type", "date"):
        if not row[field]:
            raise error(field, "필수 항목입니다.")
    unit = row["unit"]
    if unit not in UNITS.values() or unit != UNITS.get(row["ingredient"], unit):
        raise error("unit", "수량 확인 필요. 표준 품목에 맞는 단위(개, mL, g)를 입력하세요.")
    if row["record_type"] not in RECORD_TYPES:
        raise error("record_type", "지원하지 않는 행 종류입니다.")

    dates = {}
    for field in ("date", "period_start"):
        try:
            dates[field] = _iso_date(row[field]) if row[field] else None
        except ValueError:
            raise error(field, "YYYY-MM-DD 형식의 날짜를 입력하세요.") from None
    quantities = {}
    for field in ("stock_before_qty", "purchase_qty", "usage_qty", "reported_pack_days", "lead_days"):
        try:
            quantities[field] = parse_quantity(row[field])
        except ValueError as exc:
            raise error(field, str(exc)) from exc
    lead = quantities.pop("lead_days")
    if lead is not None and lead != lead.to_integral_value():
        raise error("lead_days", "0 이상의 정수를 입력하세요.")
    if quantities["reported_pack_days"] == 0:
        raise error("reported_pack_days", "한 팩 사용 일수는 양수여야 합니다.")
    event = Event(
        case_id=row["case_id"], user_id=row["user_id"], ingredient=row["ingredient"],
        unit=unit, record_type=row["record_type"], receipt_name=row["receipt_name"] or None,
        lead_days=int(lead) if lead is not None else None, line=line, **dates, **quantities,
    )
    if event.record_type in {"PURCHASE_ONLY", "PREDICT"} and event.purchase_qty is None:
        raise error("purchase_qty", "구매량을 입력하세요.")
    if event.period_start and event.period_start > event.date:
        raise error("period_start", "기간 시작일이 종료일보다 늦습니다.")
    available = event.available
    if event.usage_qty is not None and available is not None and event.usage_qty > available:
        raise error("usage_qty", "사용량이 가용 재고보다 큽니다.")
    return event


def _make_case(events: list[Event]) -> Case:
    request = events[-1]
    if request.record_type != "PREDICT":
        raise request.error("record_type", "각 사례의 마지막 행은 PREDICT여야 합니다.")
    history = events[:-1]
    observations = {}
    cycles = []
    for event in history:
        if event.record_type == "PREDICT":
            raise event.error("record_type", "사례당 PREDICT 한 행만 허용합니다.")
        for field in ("user_id", "ingredient", "unit"):
            if getattr(event, field) != getattr(request, field):
                raise event.error(field, "같은 사례의 요청과 값이 다릅니다.")
        if event.date >= request.date:
            raise event.error("date", "이력 날짜는 예측 기준일보다 앞서야 합니다.")
        if event.record_type == "OBSERVED_DAY":
            amounts = event.stock_before_qty, event.purchase_qty, event.usage_qty
            if observations.setdefault(event.date, amounts) != amounts:
                raise event.error("usage_qty", "같은 날짜의 일별 관측이 서로 다릅니다.")
        elif event.record_type == "COMPLETE_CYCLE" and event.period_start and event.usage_qty is not None:
            cycles.append(event)
    cycles.sort(key=lambda e: e.period_start)
    for earlier, later in zip(cycles, cycles[1:]):
        if later.period_start <= earlier.date:
            raise later.error("period_start", f"{earlier.line}행의 소진 기간과 겹칩니다.")
    return Case(history, request)


def read_cases(stream: TextIO) -> list[Case]:
    reader = csv.DictReader(stream, strict=True)
    groups = defaultdict(list)
    try:
        header = reader.fieldnames or []
        if header:
            header[0] = header[0].removeprefix("\ufeff")
        missing = set(INPUT_FIELDS).difference(header)
        if missing:
            raise InputError("헤더에 필요한 열이 없습니다: " + ", ".join(sorted(missing)))
        if len(set(header)) != len(header):
            raise InputError("헤더에 중복된 열 이름이 있습니다.")
        for row in reader:
            if None in row or None in row.values():
                raise InputError(f"{reader.line_num}행: 필드 수가 헤더와 다릅니다.")
            event = _parse_event({key: value.strip() for key, value in row.items()}, reader.line_num)
            groups[event.case_id].append(event)
    except csv.Error as exc:
        raise InputError(f"{reader.line_num}행: CSV 구문을 확인하세요. {exc}") from exc
    if not groups:
        raise InputError("예측할 사례가 없습니다. PREDICT 행을 추가하세요.")
    return [_make_case(events) for events in groups.values()]


def decimal_rate(rate: Fraction) -> Decimal:
    with localcontext() as context:
        context.prec = 28
        return Decimal(rate.numerator) / Decimal(rate.denominator)


def write_results(stream: TextIO, results: Iterable[Prediction]) -> None:
    writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS)
    writer.writeheader()
    for result in results:
        row = {field: getattr(result, field) for field in OUTPUT_FIELDS}
        if result.daily_usage_qty is not None:
            row["daily_usage_qty"] = decimal_rate(result.daily_usage_qty)
        writer.writerow(row)
