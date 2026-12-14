"""비교·튜닝 후보: 구매일 이전 기록에서 하루 사용량(또는 소진까지 일수)을 추정한다.

모든 후보는 운영 모델과 같은 입력만 쓴다: 유효 관측일(기록했고 재고가 있던 날)의 사용량, 구매 이력,
구매일 마감 재고. 하루 사용량을 추정하는 후보는 운영 모델과 같은 식으로 날짜를 만든다.
    소진까지 일수 = 올림(마감 재고 / 하루 사용량)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .simulate import Episode

EPS = 1e-9


@dataclass(frozen=True)
class RateEstimator:
    family: str           # 표에 쓰는 방법 이름
    param: str            # 튜닝한 값(없으면 '')
    fn: Callable[[np.ndarray, np.ndarray, int], float | None]

    @property
    def key(self) -> str:
        return f"{self.family}[{self.param}]" if self.param else self.family


def mean_all(days, use, t):
    """현재 운영 규칙: 전체 유효 관측일의 평균."""
    return float(use.sum()) / len(use) if len(use) else None


def mean_last(k: int):
    def fn(days, use, t):
        if not len(use):
            return None
        tail = use[-k:]
        return float(tail.sum()) / len(tail)
    return fn


def mean_calendar(n: int):
    """최근 n일(달력) 안의 유효 관측 평균. 그 기간에 기록이 없으면 전체 평균으로 대신한다."""
    def fn(days, use, t):
        if not len(use):
            return None
        recent = use[days >= t - n]
        return float(recent.mean()) if len(recent) else float(use.mean())
    return fn


def decay(half_life: float):
    """지수 가중 평균(EWMA): 관측일이 오래될수록 가중치를 반감기마다 절반으로."""
    def fn(days, use, t):
        if not len(use):
            return None
        w = 0.5 ** ((t - 1 - days) / half_life)
        return float((w * use).sum() / w.sum())
    return fn


def median_last(k: int):
    def fn(days, use, t):
        if not len(use):
            return None
        return float(np.median(use[-k:]))
    return fn


def croston_sba(alpha: float):
    """간헐 수요용 Croston(SBA 보정): 사용량 크기와 사용 간격을 따로 지수평활한다."""
    def fn(days, use, t):
        nz = np.flatnonzero(use > 0)
        if not len(use):
            return None
        if not len(nz):
            return 0.0
        size = float(use[nz[0]])
        interval = float(nz[0] + 1)
        for prev, cur in zip(nz, nz[1:]):
            size += alpha * (float(use[cur]) - size)
            interval += alpha * (float(cur - prev) - interval)
        # 마지막 사용 이후 아직 쓰지 않은 기간이 평균 간격보다 길면 간격 추정에 반영한다.
        since = len(use) - nz[-1]
        if since > interval:
            interval += alpha * (since - interval)
        return (1 - alpha / 2) * size / interval
    return fn


def days_from_rate(stock: float, rate: float | None, rounding: str = "ceil") -> float:
    """운영 모델과 같은 날짜 계산. 사용량 근거가 없거나 0이면 날짜를 내지 않는다(nan)."""
    if rate is None or rate <= 0:
        return math.nan
    x = stock / rate
    if rounding == "ceil":
        return float(max(1, math.ceil(x - EPS)))
    if rounding == "round":
        return float(max(1, math.floor(x + 0.5)))
    if rounding == "floor":
        return float(max(1, math.floor(x + EPS)))
    raise ValueError(rounding)


def interval_days(ep: Episode, min_purchases: int = 3, stat: str = "median") -> float:
    """영수증 구매 간격만 쓰는 기준선: 같은 수량 구매일(이번 포함)의 간격 통계."""
    s = ep.series
    buys = np.flatnonzero((s.purchase[:ep.t + 1] == ep.purchase_qty))
    if len(buys) < min_purchases:
        return math.nan
    gaps = np.diff(buys)
    value = np.median(gaps) if stat == "median" else gaps.mean()
    return float(math.ceil(value - EPS))


def oracle_days(ep: Episode) -> float:
    """참고용 상한: 앞으로의 '기대 사용 속도'를 정확히 안다고 할 때(하루하루의 우연은 모름)."""
    mean = ep.series.true_mean[ep.t + 1: ep.t + 1 + max(ep.true_days, 7)]
    return days_from_rate(ep.stock, float(mean.mean()) if len(mean) else None)


def cycle_rate(ep: Episode) -> float | None:
    """확인된 소진 기간(다 쓴 날 기록): 사용량 합 / 기간 일수 합. 운영 모델의 CONFIRMED_CYCLE."""
    cycles = [(start, end, used) for start, end, used in ep.series.cycles if end < ep.t]
    if not cycles:
        return None
    return sum(u for _, _, u in cycles) / sum(end - start + 1 for start, end, _ in cycles)


def self_report_rate(ep: Episode) -> float | None:
    """직접 입력한 한 팩 사용 일수: 이번 구매량 / 입력 일수. 운영 모델의 SELF_REPORTED."""
    days = ep.series.reported_pack_days
    return ep.purchase_qty / days if days else None


def stock_diff_rate(ep: Episode) -> float | None:
    """비교 후보: 구매할 때마다 입력한 '구매 직전 잔량'의 차이로 사용량을 계산한다.

    직전 구매의 마감 재고 - 이번 구매 직전 잔량 = 그 사이 사용량. 일별 기록 습관과 무관하다.
    잔량이 0이면 언제 떨어졌는지 몰라 사용 속도를 낮게 본다(그대로 포함).
    """
    s = ep.series
    buys = np.flatnonzero(s.purchase[:ep.t + 1] > 0)
    used = days = 0.0
    for p, q in zip(buys, buys[1:]):
        remaining = max(0.0, s.stock_start[q] - s.used[q])
        used += s.closing[p] - remaining
        days += q - p
    return used / days if days and used > 0 else None


def obs_std(ep: Episode) -> float | None:
    return float(ep.obs_use.std()) if len(ep.obs_use) >= 2 else None


def policy_days(ep, min_obs: int, sources=("cycle", "self")) -> float:
    """운영 모델의 근거 선택 순서에 '최소 관측 일수'를 둔 변형. min_obs=1이 현재 운영 순서다."""
    n = len(ep.obs_days)
    if n and n >= min_obs:
        return days_from_rate(ep.stock, mean_all(ep.obs_days, ep.obs_use, ep.t))
    rates = {"cycle": cycle_rate, "self": self_report_rate}
    for key in ("cycle", "self"):
        rate = rates[key](ep) if key in sources else None
        if rate:
            return days_from_rate(ep.stock, rate)
    if n:
        return days_from_rate(ep.stock, mean_all(ep.obs_days, ep.obs_use, ep.t))
    if "self" not in sources and (rate := self_report_rate(ep)):
        return days_from_rate(ep.stock, rate)
    return math.nan


def tuning_grid() -> list[RateEstimator]:
    grid = [RateEstimator("전체 평균(현재)", "", mean_all)]
    grid += [RateEstimator("최근 기록 K일 평균", str(k), mean_last(k))
             for k in (7, 14, 21, 28, 42, 56, 84, 112, 140)]
    grid += [RateEstimator("최근 N일(달력) 평균", str(n), mean_calendar(n)) for n in (14, 28, 56, 84, 112)]
    grid += [RateEstimator("지수 가중 평균", str(h), decay(h)) for h in (7, 14, 28, 42, 56, 84, 112)]
    grid += [RateEstimator("Croston-SBA", str(a), croston_sba(a)) for a in (0.05, 0.1, 0.2, 0.3)]
    grid += [RateEstimator("중앙값", str(k), median_last(k)) for k in (14, 28, 84)]
    return grid
