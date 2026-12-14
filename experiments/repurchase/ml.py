"""머신러닝 비교 후보: 여러 가구의 구매 사례로 학습한 Gradient Boosting.

규칙 모델과 같은 정보(구매일 이전 유효 관측, 구매 이력, 마감 재고)로 만든 특징에서
log(소진까지 일수)를 예측한다. 하이퍼파라미터는 개발용 가구만으로 가구 단위 교차검증해 고른다.
"""
from __future__ import annotations

import math
from itertools import product

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from .estimators import croston_sba, decay, mean_all, mean_last
from .simulate import INGREDIENTS, START, Episode

FEATURES = (
    "is_egg", "is_soy", "is_sugar", "log_stock", "log_purchase", "n_obs", "zero_share_28",
    "cv_28", "days_since_use", "days_since_last_log", "weekday", "gap_since_prev_buy",
    "h_mean_all", "h_last7", "h_last14", "h_last28", "h_decay14", "h_croston",
)
STOCK_FEATURES = ("log_stock", "h_mean_all", "h_last7", "h_last14", "h_last28", "h_decay14", "h_croston")
CAP = 400.0


def _horizon(stock: float, rate: float | None) -> float:
    if rate is None or rate <= 0:
        return math.log(CAP)
    return math.log(min(CAP, stock / rate))


def features(ep: Episode, stock: float | None = None) -> list[float]:
    stock = float(ep.stock if stock is None else stock)
    days, use, t = ep.obs_days, ep.obs_use, ep.t
    name = ep.series.ingredient.name
    last28 = use[-28:]
    used_days = days[use > 0]
    buys = np.flatnonzero(ep.series.purchase[:t] > 0)
    rates = (mean_all(days, use, t), mean_last(7)(days, use, t), mean_last(14)(days, use, t),
             mean_last(28)(days, use, t), decay(14)(days, use, t), croston_sba(0.1)(days, use, t))
    return [
        float(name == INGREDIENTS[0].name), float(name == INGREDIENTS[1].name),
        float(name == INGREDIENTS[2].name), math.log(stock), math.log(ep.purchase_qty), float(len(use)),
        float((last28 == 0).mean()) if len(last28) else 1.0,
        float(last28.std() / last28.mean()) if len(last28) and last28.mean() > 0 else 0.0,
        float(t - used_days[-1]) if len(used_days) else float(t),
        float(t - days[-1]) if len(days) else float(t),
        float((START.weekday() + t) % 7),
        float(t - buys[-1]) if len(buys) else float(t),
        *(_horizon(stock, r) for r in rates),
    ]


def matrix(eps: list[Episode], stock_scale: float = 1.0) -> np.ndarray:
    return np.array([features(e, e.stock * stock_scale) for e in eps])


def target(eps: list[Episode]) -> np.ndarray:
    return np.log(np.array([e.true_days for e in eps], float))


GRID = {
    "learning_rate": (0.05, 0.1),
    "max_leaf_nodes": (15, 31),
    "min_samples_leaf": (20, 60),
}


def make_model(params: dict, seed: int = 0, monotonic: bool = False) -> HistGradientBoostingRegressor:
    cst = [1 if f in STOCK_FEATURES else 0 for f in FEATURES] if monotonic else None
    return HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=400, early_stopping=True, validation_fraction=0.15,
        n_iter_no_change=20, random_state=seed, monotonic_cst=cst, **params)


def tune(eps: list[Episode], X: np.ndarray | None = None, folds: int = 5) -> tuple[dict, list[dict]]:
    """가구 단위 GroupKFold로 하이퍼파라미터를 고른다. 지표는 소진일 MAE(일)."""
    X = matrix(eps) if X is None else X
    y = target(eps)
    truth = np.exp(y)
    groups = np.array([e.series.household for e in eps])
    log = []
    for values in product(*GRID.values()):
        params = dict(zip(GRID, values))
        errors = np.zeros(len(eps))
        for train, valid in GroupKFold(folds).split(X, y, groups):
            model = make_model(params).fit(X[train], y[train])
            errors[valid] = np.abs(np.round(np.exp(model.predict(X[valid]))) - truth[valid])
        log.append({**params, "cv_mae": float(errors.mean())})
    best = min(log, key=lambda row: row["cv_mae"])
    return {k: best[k] for k in GRID}, log


def predict_days(model, X: np.ndarray) -> np.ndarray:
    return np.maximum(1.0, np.round(np.exp(model.predict(X))))
