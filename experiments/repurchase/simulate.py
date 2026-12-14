"""재구매 모델 실험용 가상 가구 시뮬레이터.

실사용 DB가 없으므로 실제 소진일(정답)을 알 수 있는 가상 가구를 만든다. 한 가구는 달걀·간장·설탕을
모두 쓰며, 품목마다 하루 수요(재고와 무관한 사용 욕구), 실제 사용량(재고 한도 안), 장보기, 사용 기록을
날짜별로 생성한다.

평가 시점은 앱 사용 기간(HISTORY_DAYS) 안의 각 구매일이다. 모델은 구매일 이전 기록만 보고, 정답은
'그날 이후 다시 사지 않았다면 재고가 바닥나는 날'(누적 수요가 구매 직후 재고 이상이 되는 첫날)이다.
이는 운영 모델의 정의(구매일 마감 재고, 다음 날부터 사용)와 같다.

현실 요인(가정)은 SimConfig에 모았다. 결론이 이 가정에 얼마나 민감한지는 run.py의 민감도 실험에서 본다.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date

import numpy as np

START = date(2026, 6, 1)      # 시뮬레이션 0일 차(월요일)
HISTORY_DAYS = 196            # 앱을 쓴 28주. 이 기간의 구매일이 평가 시점이 된다.
FUTURE_DAYS = 420             # 정답 소진일을 계산하기 위한 이후 수요
TOTAL_DAYS = HISTORY_DAYS + FUTURE_DAYS
MIN_HISTORY_DAYS = 1          # 앱 사용 이튿날부터의 구매를 평가한다(신규 사용자 포함).
MAX_HORIZON_DAYS = 365        # 1년 넘게 쓰는 재고는 평가에서 뺀다.


@dataclass(frozen=True)
class SimConfig:
    shift_prob: float = 0.35            # 사용 속도가 한 번 크게(1.25~2배) 바뀌는 품목 비율
    weekend_prob: float = 0.5           # 주말에 1.3~1.8배 더 쓰는 가구 비율
    absence_every_days: float = 45.0    # 평균 며칠에 한 번 2~7일 집을 비우는가(여행·외식)
    use_only_logger_prob: float = 0.25  # 사용한 날 위주로 기록하는 사용자 비율(안 쓴 날 기록 확률 1/4)
    pause_prob: float = 0.15            # 2~6주 동안 기록을 쉬는 사용자 비율
    guest_prob: float = 0.02            # 손님 등으로 그날 사용량이 2.5배가 되는 날의 비율
    log_noise: float = 0.15             # 간장·설탕 사용량 기록의 눈대중 오차(로그 표준편차)
    self_report_prob: float = 0.5       # '한 팩을 며칠 쓰나'를 직접 입력한 품목 비율
    self_report_sigma: float = 0.35     # 그 입력의 오차(로그 표준편차)
    cycle_record_prob: float = 0.7      # 다 쓴 날을 기록하는 비율


@dataclass(frozen=True)
class Ingredient:
    name: str
    unit: str
    packs: tuple[int, ...]
    intermittent: bool                  # 매일 쓰지 않고 쓰는 날에 몰아 쓰는 품목


INGREDIENTS = (
    Ingredient("달걀", "개", (10, 15, 30), False),
    Ingredient("간장", "mL", (200, 500, 900), True),
    Ingredient("설탕", "g", (300, 500, 1000), True),
)


@dataclass
class Series:
    """한 가구의 한 품목 전체 기록."""

    sid: int
    household: int
    ingredient: Ingredient
    pack: int
    base_rate: float
    flags: dict
    demand: np.ndarray          # TOTAL_DAYS, 재고와 무관한 하루 수요
    true_mean: np.ndarray       # TOTAL_DAYS, 수요의 기대값(오라클 참고용)
    stock_start: np.ndarray     # TOTAL_DAYS, 아침 재고
    purchase: np.ndarray        # TOTAL_DAYS, 그날 아침 구매량
    used: np.ndarray            # TOTAL_DAYS, 실제 사용량(가용 재고 이하)
    closing: np.ndarray         # TOTAL_DAYS, 마감 재고
    logged: np.ndarray          # HISTORY_DAYS, 그날 사용량을 기록했는가
    logged_use: np.ndarray      # HISTORY_DAYS, 기록한 사용량(눈대중 오차 포함)
    reported_pack_days: int | None  # 사용자가 직접 입력한 '한 팩 사용 일수'(없으면 None)
    cycles: list[tuple[int, int, int]] = field(default_factory=list)  # (시작일, 소진일, 사용량)

    @property
    def valid_days(self) -> np.ndarray:
        """운영 모델이 쓰는 유효 관측일: 기록했고 재고가 있던 날."""
        h = HISTORY_DAYS
        available = self.stock_start[:h] + self.purchase[:h]
        return np.flatnonzero(self.logged & (available > 0))


@dataclass(frozen=True)
class Episode:
    """평가 단위: 한 품목을 산 날 한 번의 예측."""

    series: Series
    t: int                       # 구매일(평가 시점)
    stock: int                   # 구매일 마감 재고(구매 직전 잔량 + 구매량 - 당일 사용)
    purchase_qty: int
    true_days: int               # 정답: 구매일부터 실제 소진일까지 일수
    next_purchase_gap: int | None  # 실제 다음 구매까지 일수
    obs_days: np.ndarray         # 구매일 이전 유효 관측일
    obs_use: np.ndarray          # 그날 기록한 사용량


def _pick_pack(packs: tuple[int, ...], rate: float, target_days: float) -> int:
    return min(packs, key=lambda p: abs(np.log(p / max(rate, 1e-6) / target_days)))


def simulate(n_households: int, seed: int, cfg: SimConfig = SimConfig()) -> list[Series]:
    rng = np.random.default_rng(seed)
    days = np.arange(TOTAL_DAYS)
    weekend = (START.weekday() + days) % 7 >= 5
    h_days = HISTORY_DAYS
    out: list[Series] = []
    for hh in range(n_households):
        # 가구 공통 특성
        weekend_mult = rng.uniform(1.3, 1.8) if rng.random() < cfg.weekend_prob else 1.0
        present = np.ones(TOTAL_DAYS, bool)
        for _ in range(rng.poisson(TOTAL_DAYS / cfg.absence_every_days)):
            s = rng.integers(0, TOTAL_DAYS)
            present[s:s + rng.integers(2, 8)] = False
        compliance = rng.uniform(0.6, 1.0)
        use_only = rng.random() < cfg.use_only_logger_prob
        pause = np.zeros(h_days, bool)
        paused = rng.random() < cfg.pause_prob
        if paused:
            s = rng.integers(0, h_days)
            pause[s:s + rng.integers(14, 43)] = True
        shop_prob = rng.uniform(0.3, 0.9)
        reorder_days = rng.uniform(0.5, 3.0)   # 남은 재고가 며칠분 이하면 장보기 목록에 올린다
        for ing in INGREDIENTS:
            mult = np.where(weekend, weekend_mult, 1.0)
            period, phase = rng.uniform(60, 180), rng.uniform(0, 2 * np.pi)
            mult = mult * np.exp(0.15 * np.sin(2 * np.pi * days / period + phase))  # 완만한 계절 변화
            shifted = rng.random() < cfg.shift_prob
            shift_day, shift_mult = None, 1.0
            if shifted:
                shift_day = int(rng.integers(21, h_days + 60))
                shift_mult = float(np.exp(rng.uniform(np.log(1.25), np.log(2.0)) * rng.choice([-1, 1])))
                mult[shift_day:] *= shift_mult
            mult = mult * present
            guest = (rng.random(TOTAL_DAYS) < cfg.guest_prob) & present
            if not ing.intermittent:
                rate = float(np.clip(rng.lognormal(np.log(1.2), 0.5), 0.25, 4.5))
                mu = rate * mult
                demand = rng.poisson(rng.gamma(3.0, mu / 3.0 + 1e-12)).astype(float)
                demand[guest] = np.ceil(demand[guest] * 2.5)
                true_mean = mu
                target_days = rng.uniform(5, 14)
            else:
                if ing.name == "간장":
                    p, amount = rng.uniform(0.25, 0.85), rng.uniform(4, 18)
                else:
                    p, amount = rng.uniform(0.12, 0.45), rng.uniform(15, 40)
                rate = p * amount
                sm = np.sqrt(mult)
                p_day = np.minimum(0.95, p * sm)
                use = rng.random(TOTAL_DAYS) < p_day
                size = rng.gamma(3.0, amount * sm / 3.0 + 1e-12)
                demand = np.where(use, np.maximum(1.0, np.round(size)), 0.0)
                demand[guest] = np.round(demand[guest] * 2.5)
                true_mean = p_day * amount * sm
                target_days = rng.uniform(20, 70)
            pack = _pick_pack(ing.packs, rate, target_days)

            stock_start = np.zeros(TOTAL_DAYS)
            purchase = np.zeros(TOTAL_DAYS)
            used = np.zeros(TOTAL_DAYS)
            closing = np.zeros(TOTAL_DAYS)
            u_shop, u_impulse, u_pack = rng.random((3, TOTAL_DAYS))
            other_pack = rng.choice(ing.packs, TOTAL_DAYS)
            stock = float(np.round(rng.uniform(0, pack)))
            belief, pending = rate, False
            recent = []
            for d in range(TOTAL_DAYS):
                buy = 0.0
                shop = u_shop[d] < (shop_prob if stock > 0 else min(1.0, shop_prob + 0.4))
                if shop and (pending or u_impulse[d] < 0.02):   # 장보기 목록 또는 미리 사 두기
                    buy = float(pack if u_pack[d] > 0.15 else other_pack[d])
                    pending = False
                stock_start[d], purchase[d] = stock, buy
                available = stock + buy
                used[d] = min(demand[d], available)
                stock = available - used[d]
                closing[d] = stock
                if available > 0:
                    recent.append(used[d])
                    if len(recent) > 14:
                        recent.pop(0)
                    belief = max(0.6 * belief + 0.4 * (sum(recent) / len(recent)), 0.05 * rate)
                if not pending and stock <= belief * reorder_days:
                    pending = True

            log_prob = np.full(h_days, compliance)
            log_prob[~present[:h_days]] *= 0.3
            if use_only:
                log_prob[used[:h_days] == 0] *= 0.25
            log_prob[pause] = 0.0
            logged = rng.random(h_days) < log_prob
            logged_use = used[:h_days].copy()
            if ing.intermittent:
                logged_use = np.round(logged_use * rng.lognormal(0.0, cfg.log_noise, h_days))
            reported = max(1, int(round(pack / rate * rng.lognormal(0.0, cfg.self_report_sigma))))
            if rng.random() >= cfg.self_report_prob:
                reported = None

            series = Series(
                sid=len(out), household=hh, ingredient=ing, pack=pack, base_rate=rate,
                flags=dict(shift=shifted, shift_day=shift_day, shift_mult=shift_mult,
                           weekend=weekend_mult > 1.0, use_only_logger=use_only, paused=paused,
                           compliance=compliance),
                demand=demand, true_mean=true_mean, stock_start=stock_start, purchase=purchase,
                used=used, closing=closing, logged=logged, logged_use=logged_use,
                reported_pack_days=reported,
            )
            series.cycles = _confirmed_cycles(series, rng, cfg.cycle_record_prob)
            out.append(series)
    return out


def _confirmed_cycles(s: Series, rng: np.random.Generator, record_prob: float):
    """구매 후 다음 구매 전에 재고가 바닥난 기간을 '다 쓴 날' 기록으로 만든다."""
    h = HISTORY_DAYS
    buys = np.flatnonzero(s.purchase[:h] > 0)
    cycles = []
    for p, nxt in zip(buys, list(buys[1:]) + [h]):
        empty = np.flatnonzero(s.closing[p + 1:nxt] == 0)
        if len(empty) and s.closing[p] > 0 and rng.random() < record_prob:
            end = p + 1 + int(empty[0])
            cycles.append((int(p + 1), end, int(s.closing[p])))
    return cycles


def episodes(series_list: list[Series]) -> list[Episode]:
    out = []
    for s in series_list:
        cum = np.cumsum(s.demand)
        all_buys = np.flatnonzero(s.purchase > 0)
        valid = s.valid_days
        for t in all_buys[all_buys < HISTORY_DAYS]:
            t = int(t)
            stock = s.closing[t]
            if t < MIN_HISTORY_DAYS or stock <= 0:
                continue
            first = int(np.searchsorted(cum, cum[t] + stock - 1e-9, side="left"))
            if first >= TOTAL_DAYS or first - t > MAX_HORIZON_DAYS:
                continue  # 시뮬레이션 기간 안에 소진되지 않음(정답 없음)
            later = all_buys[all_buys > t]
            n_obs = int(np.searchsorted(valid, t))
            obs_days = valid[:n_obs]
            out.append(Episode(
                series=s, t=t, stock=int(stock), purchase_qty=int(s.purchase[t]),
                true_days=first - t,
                next_purchase_gap=int(later[0] - t) if len(later) else None,
                obs_days=obs_days, obs_use=s.logged_use[obs_days],
            ))
    return out


def with_overrides(cfg: SimConfig, **kwargs) -> SimConfig:
    return replace(cfg, **kwargs)
