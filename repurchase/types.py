from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext
from fractions import Fraction


class InputError(ValueError):
    """사용자가 입력 파일에서 보정할 수 있는 오류."""


def sum_quantities(values: Iterable[Decimal]) -> Decimal:
    """Preserve input precision when adding stock or summing observations."""
    amounts = [value for value in values if value]
    if not amounts:
        return Decimal(0)
    highest = max(value.adjusted() for value in amounts)
    lowest = min(value.as_tuple().exponent for value in amounts)
    with localcontext() as context:
        context.prec = max(context.prec, highest - lowest + 1 + len(str(len(amounts))))
        return sum(amounts, Decimal(0))


@dataclass(frozen=True)
class Event:
    case_id: str
    user_id: str
    ingredient: str
    unit: str
    record_type: str
    date: date
    receipt_name: str | None
    period_start: date | None
    stock_before_qty: Decimal | None
    purchase_qty: Decimal | None
    usage_qty: Decimal | None
    lead_days: int | None
    reported_pack_days: Decimal | None
    line: int

    def error(self, field: str, message: str) -> InputError:
        return InputError(f"{self.line}행 [{self.case_id}] {field}: {message}")

    @property
    def available(self) -> Decimal | None:
        if self.stock_before_qty is None or self.purchase_qty is None:
            return None
        return sum_quantities((self.stock_before_qty, self.purchase_qty))


@dataclass(frozen=True)
class Case:
    history: list[Event]
    request: Event


@dataclass(frozen=True)
class Evidence:
    basis: str
    observed_days: int = 0
    observed_usage_qty: Decimal | None = None
    daily_usage_qty: Fraction | None = None
    interval_buy_date: date | None = None
    comparable_purchase_count: int = 0


@dataclass(frozen=True, kw_only=True)
class Prediction(Evidence):
    # 상속한 근거와 화면용 구매 횟수를 사용하고 출력 열은 CSV 계층에서 선택한다.
    case_id: str
    stock_qty: Decimal | None = None
    depletion_date: date | None = None
    recommended_buy_date: date | None = None
    safety_days: int = 0  # 권장일에 반영한 안전 여유일(화면 표시용, CSV 출력 열 아님)
