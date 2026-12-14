from dataclasses import asdict
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction
from math import ceil, floor
from statistics import median

from .types import Event, Evidence, Prediction, sum_quantities


def select_evidence(history: list[Event], request: Event) -> Evidence:
    observed = {}
    cycles = []
    purchase_dates = set()
    for event in history:
        if event.record_type == "OBSERVED_DAY":
            available = event.available
            if available is not None and available > 0 and event.usage_qty is not None:
                observed[event.date] = event.usage_qty
        elif event.record_type == "COMPLETE_CYCLE":
            if event.period_start is not None and event.usage_qty is not None:
                cycles.append(event)
        elif event.record_type == "PURCHASE_ONLY" and event.purchase_qty == request.purchase_qty:
            purchase_dates.add(event.date)

    if observed:
        days = len(observed)
        used = sum_quantities(observed.values())
        basis = "ZERO_USAGE" if used == 0 else "USAGE_HISTORY"
        return Evidence(basis, days, used, Fraction(used) / days)
    if cycles:
        days = sum((e.date - e.period_start).days + 1 for e in cycles)
        used = sum_quantities(e.usage_qty for e in cycles)
        return Evidence("CONFIRMED_CYCLE", days, used, Fraction(used) / days)

    if request.purchase_qty and request.reported_pack_days:
        rate = Fraction(request.purchase_qty) / Fraction(request.reported_pack_days)
        return Evidence("SELF_REPORTED", daily_usage_qty=rate)

    if request.purchase_qty:
        purchase_dates.add(request.date)
        dates = sorted(purchase_dates)
        if len(dates) >= 3:
            gaps = [(later - earlier).days for earlier, later in zip(dates, dates[1:])]
            next_purchase = dates[-1] + timedelta(days=ceil(median(gaps)))
            return Evidence("PURCHASE_INTERVAL", interval_buy_date=next_purchase,
                            comparable_purchase_count=len(dates))
    return Evidence("INSUFFICIENT_HISTORY", comparable_purchase_count=len(purchase_dates))


# 실험 E8(experiments/repurchase)에서 고른 안전 여유 비율. 품절률 목표 10%를 기준으로 골랐다.
# 2026-12-14 기획 결정으로 기본값이 되었다(PRD 권장 재구매일 정의). 0을 주면 여유 없이 계산한다.
TUNED_SAFETY_RATIO = Fraction(2, 5)
DEFAULT_SAFETY_RATIO = TUNED_SAFETY_RATIO


def safety_days(days: int, safety_ratio: Fraction) -> int:
    """안전 여유일 = 내림(소진까지 일수 × 비율). 예측 기간이 길수록 오차가 커지므로 기간에 비례한다."""
    return floor(Fraction(safety_ratio) * days)


def dates_for_stock(as_of: date, stock: Decimal | None, rate: Fraction | None,
                    lead_days: int, safety_ratio: Fraction = DEFAULT_SAFETY_RATIO
                    ) -> tuple[date | None, date | None]:
    if stock is None:
        return None, None
    if rate is None or rate <= 0:
        return None, as_of if stock == 0 else None
    days = ceil(Fraction(stock) / rate)
    depletion = as_of + timedelta(days=days)
    recommended = as_of + timedelta(days=max(0, days - lead_days - safety_days(days, safety_ratio)))
    return depletion, recommended


def predict(history: list[Event], request: Event,
            safety_ratio: Fraction = DEFAULT_SAFETY_RATIO) -> Prediction:
    """해석된 한 사례의 구매일 마감 재고를 기준으로 예측한다.

    권장 재구매일은 소진일에서 미리 장볼 일수와 안전 여유 '내림(소진까지 일수 × 비율)'을 뺀다.
    기본 비율은 0.4이고, 0을 주면 여유 없이 소진일 - 미리 장볼 일수다.
    """
    if not 0 <= safety_ratio < 1:
        raise ValueError("안전 여유 비율은 0 이상 1 미만이어야 합니다.")
    stock = request.available
    try:
        evidence = select_evidence(history, request)
        depletion, recommended = dates_for_stock(
            request.date, stock, evidence.daily_usage_qty, request.lead_days or 0, safety_ratio
        )
    except OverflowError as exc:
        raise request.error("date", "예측 날짜가 지원하는 달력 범위를 벗어납니다.") from exc
    buffer = (depletion - recommended).days - (request.lead_days or 0) if depletion and recommended else 0
    return Prediction(**asdict(evidence), case_id=request.case_id, stock_qty=stock,
                      depletion_date=depletion, recommended_buy_date=recommended,
                      safety_days=max(0, buffer))
