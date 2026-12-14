"""채점 지표와 가구 단위 부트스트랩."""
from __future__ import annotations

import numpy as np

ING = ("달걀", "간장", "설탕")


def summarize(pred: np.ndarray, truth: np.ndarray) -> dict:
    """소진일 예측 지표. pred는 '구매일부터 예상 소진일까지 일수'이며 nan은 날짜를 내지 않은 경우."""
    covered = ~np.isnan(pred)
    out = {"n": int(len(pred)), "coverage": float(covered.mean()) if len(pred) else np.nan}
    if not covered.any():
        return out | dict(mae=np.nan, bias=np.nan, medae=np.nan, p90=np.nan, hit1=np.nan, hit3=np.nan, wape=np.nan)
    e = pred[covered] - truth[covered]
    a = np.abs(e)
    return out | dict(
        mae=float(a.mean()), bias=float(e.mean()), medae=float(np.median(a)), p90=float(np.percentile(a, 90)),
        hit1=float((a <= 1).mean()), hit3=float((a <= 3).mean()), wape=float(a.sum() / truth[covered].sum()),
    )


def objective(pred: np.ndarray, truth: np.ndarray, ing: np.ndarray, weights: np.ndarray | None = None) -> float:
    """튜닝 목표: 품목별 오차율(절대오차 합 / 실제 소진 기간 합)의 세 품목 평균. 낮을수록 좋다.

    품목마다 소진 기간의 규모(달걀 약 열흘, 간장·설탕 두세 달)가 달라 일 단위 MAE를 그대로 더하면
    간장·설탕이 목표를 좌우한다. 기간 대비 비율로 바꿔 세 품목을 같은 무게로 본다.
    """
    w = np.ones(len(pred)) if weights is None else weights
    rates = []
    for g in ING:
        m = (ing == g) & ~np.isnan(pred)
        if not m.any():
            continue
        rates.append(float((w[m] * np.abs(pred[m] - truth[m])).sum() / (w[m] * truth[m]).sum()))
    return float(np.mean(rates)) if rates else np.nan


def bootstrap_diff(pred_a: np.ndarray, pred_b: np.ndarray, truth: np.ndarray, ing: np.ndarray,
                   household: np.ndarray, reps: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """objective(b) - objective(a)의 가구 단위 부트스트랩 95% 구간. 음수면 b가 a보다 좋다."""
    rng = np.random.default_rng(seed)
    both = ~np.isnan(pred_a) & ~np.isnan(pred_b)
    pred_a, pred_b, truth, ing, household = (x[both] for x in (pred_a, pred_b, truth, ing, household))
    ids, inverse = np.unique(household, return_inverse=True)
    point = objective(pred_b, truth, ing) - objective(pred_a, truth, ing)
    diffs = np.empty(reps)
    for r in range(reps):
        counts = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)))
        w = counts[inverse].astype(float)
        diffs[r] = objective(pred_b, truth, ing, w) - objective(pred_a, truth, ing, w)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return point, float(lo), float(hi)


def buffer_outcome(pred_days: np.ndarray, truth: np.ndarray, lead: int, buffer: np.ndarray) -> dict:
    """권장 재구매일 평가. 권장일 = 구매일 + max(0, 예상 일수 - lead - buffer).

    품절: 권장일이 실제 소진일보다 늦다(권장일까지 기다리면 이미 떨어짐).
    조기 일수: 품절이 아닐 때 권장일부터 실제 소진일까지 남은 일수(미리 산 만큼 재고가 겹친다).
    """
    m = ~np.isnan(pred_days)
    rec = np.maximum(0, pred_days[m] - lead - buffer[m])
    gap = truth[m] - rec
    stockout = gap < 0
    return dict(
        n=int(m.sum()), stockout=float(stockout.mean()),
        early_days=float(gap[~stockout].mean()) if (~stockout).any() else np.nan,
        short_days=float((-gap[stockout]).mean()) if stockout.any() else 0.0,
        median_gap=float(np.median(gap)),
    )
