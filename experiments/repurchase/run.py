"""재구매 모델 비교·튜닝 실험.

    python -m experiments.repurchase.run            # 전체 실험(수 분)
    python -m experiments.repurchase.run --quick    # 가구 수를 줄인 빠른 확인

개발용 가구(DEV_SEED)로 모든 튜닝·선택을 하고, 따로 만든 평가용 가구(TEST_SEED)에서 최종 성능을 잰다.
결과는 experiments/repurchase/reports/ 에 CSV·PNG·summary.md·decision.json으로 쓴다(저장소에는 올리지 않음).

실험 목록
 E1 사용 속도 추정 방법·기간 튜닝 (개발)       E5 가정이 바뀔 때의 민감도 (별도 가구)
 E2 날짜 올림 방식 (개발)                      E6 근거 우선순위와 최소 관측 일수 (개발→평가)
 E3 모델 비교 (평가)                           E7 구매 간격 예상일 튜닝 (개발→평가)
 E4 머신러닝 학습 데이터 양 (평가)             E8 권장 재구매일 여유일 튜닝 (개발→평가)
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from . import estimators as est
from . import ml
from .metrics import ING, bootstrap_diff, buffer_outcome, objective, summarize
from .estimators import policy_days
from .simulate import SimConfig, episodes, simulate

OUT = Path(__file__).resolve().parent / "reports"
DEV_SEED, TEST_SEED, SENS_SEED = 11, 22, 33
LEAD_DAYS = 1                 # 시연 기본값: 소진 하루 전에 장보기
STOCKOUT_TARGET = 0.10        # 권장일을 따랐을 때 품절 비율 목표(기획 결정 사항, 바꿔 실행 가능)
CURRENT = "전체 평균(현재)"


class Split:
    def __init__(self, name: str, eps):
        self.name = name
        self.eps = eps
        self.truth = np.array([e.true_days for e in eps], float)
        self.ing = np.array([e.series.ingredient.name for e in eps])
        self.household = np.array([e.series.household for e in eps])
        self.n_obs = np.array([len(e.obs_days) for e in eps])
        self.next_gap = np.array([np.nan if e.next_purchase_gap is None else e.next_purchase_gap for e in eps])
        self.flags = {k: np.array([e.series.flags[k] for e in eps])
                      for k in ("shift", "use_only_logger", "weekend", "paused")}

    def rate_days(self, fn, rounding: str = "ceil") -> np.ndarray:
        return np.array([est.days_from_rate(e.stock, fn(e.obs_days, e.obs_use, e.t), rounding) for e in self.eps])

    def evidence_days(self, rate_fn) -> np.ndarray:
        return np.array([est.days_from_rate(e.stock, rate_fn(e)) for e in self.eps])


def ingredient_rows(label: dict, pred: np.ndarray, s: Split, mask: np.ndarray) -> list[dict]:
    rows = [label | {"품목": "전체(품목 평균)", "objective": objective(pred[mask], s.truth[mask], s.ing[mask]),
                     "coverage": float((~np.isnan(pred[mask])).mean()), "n": int(mask.sum())}]
    for g in ING:
        m = mask & (s.ing == g)
        rows.append(label | {"품목": g} | summarize(pred[m], s.truth[m]))
    return rows


# ---------------------------------------------------------------- E1·E2
def e1_rate_tuning(dev: Split):
    usable = dev.n_obs > 0
    rows, preds = [], {}
    for r in est.tuning_grid():
        p = dev.rate_days(r.fn)
        preds[r.key] = p
        rows += ingredient_rows({"방법": r.family, "값": r.param, "key": r.key}, p, dev, usable)
    df = pd.DataFrame(rows)
    overall = df[df["품목"] == "전체(품목 평균)"].sort_values("objective")
    # 중앙값은 간헐 품목에서 0이 되어 날짜를 못 내므로(커버리지 미달) 선택 대상에서 뺀다.
    eligible = overall[overall["coverage"] >= overall.loc[overall["key"] == CURRENT, "coverage"].iloc[0] - 0.005]
    best_by_family = eligible.groupby("방법", sort=False).head(1)
    return df, best_by_family, eligible.iloc[0]["key"]


def e2_rounding(dev: Split, fn):
    usable = dev.n_obs > 0
    rows = []
    for rounding in ("ceil", "round", "floor"):
        rows += ingredient_rows({"올림 방식": rounding}, dev.rate_days(fn, rounding), dev, usable)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 보정계수
def fit_scale(s: Split, fn, mask=None) -> dict:
    """현재 규칙 + 품목별 보정계수: 올림 전 일수에 곱할 계수를 개발 데이터 MAE 최소로 고른다."""
    mask = np.ones(len(s.eps), bool) if mask is None else mask
    raw = np.array([(e.stock / r if (r := fn(e.obs_days, e.obs_use, e.t)) else np.nan) for e in s.eps])
    grid = np.round(np.arange(0.5, 2.001, 0.01), 2)
    scales = {}
    for g in ING:
        m = mask & (s.ing == g) & ~np.isnan(raw)
        errs = [np.abs(np.maximum(1, np.ceil(raw[m] * c - est.EPS)) - s.truth[m]).mean() for c in grid]
        scales[g] = float(grid[int(np.argmin(errs))])
    return scales


def apply_scale(s: Split, fn, scales: dict) -> np.ndarray:
    out = []
    for e, g in zip(s.eps, s.ing):
        r = fn(e.obs_days, e.obs_use, e.t)
        out.append(math.nan if not r else float(max(1, math.ceil(e.stock / r * scales[g] - est.EPS))))
    return np.array(out)


# ---------------------------------------------------------------- E3
def e3_compare(dev: Split, test: Split, grid_best, tuned_key: str, gbm_params: dict, Xd, Xt):
    usable = test.n_obs > 0
    by_key = {r.key: r for r in est.tuning_grid()}
    cands: dict[str, np.ndarray] = {}
    cands["구매 간격(영수증만)"] = np.array([est.interval_days(e) for e in test.eps])
    cands[CURRENT] = test.rate_days(est.mean_all)
    for _, row in grid_best.iterrows():
        if row["key"] != CURRENT:
            cands[row["key"]] = test.rate_days(by_key[row["key"]].fn)
    cands["중앙값[28]"] = test.rate_days(est.median_last(28))
    cands["구매 시 잔량 차분"] = test.evidence_days(est.stock_diff_rate)
    scales = fit_scale(dev, est.mean_all, dev.n_obs > 0)
    cands["현재 규칙 + 품목별 보정계수"] = apply_scale(test, est.mean_all, scales)
    y = ml.target(dev.eps)
    gbm = ml.make_model(gbm_params).fit(Xd, y)
    cands["Gradient Boosting"] = ml.predict_days(gbm, Xt)
    gbm_mono = ml.make_model(gbm_params, monotonic=True).fit(Xd, y)
    cands["Gradient Boosting(재고 단조 제약)"] = ml.predict_days(gbm_mono, Xt)
    cands["오라클(참고: 미래 기대 속도를 앎)"] = np.array([est.oracle_days(e) for e in test.eps])

    rows = []
    base = cands[CURRENT]
    for name, p in cands.items():
        point, lo, hi = bootstrap_diff(base[usable], p[usable], test.truth[usable], test.ing[usable],
                                       test.household[usable])
        for row in ingredient_rows({"후보": name}, p, test, usable):
            if row["품목"].startswith("전체"):
                row |= {"현재 대비 차이": point, "차이 95% 하한": lo, "차이 95% 상한": hi}
            rows.append(row)
    # 단조성: 같은 사례에서 재고만 1.5배로 늘렸을 때 예상 소진일이 오히려 당겨지는 비율
    mono = {}
    X15 = ml.matrix(test.eps, 1.5)
    for name, model in (("Gradient Boosting", gbm), ("Gradient Boosting(재고 단조 제약)", gbm_mono)):
        before, after = ml.predict_days(model, Xt), ml.predict_days(model, X15)
        mono[name] = {"earlier": float((after < before).mean()), "unchanged": float((after == before).mean())}
    rule_after = np.array([est.days_from_rate(e.stock * 1.5, est.mean_all(e.obs_days, e.obs_use, e.t))
                           for e in test.eps])
    ok = ~np.isnan(base)
    mono[CURRENT] = {"earlier": float((rule_after[ok] < base[ok]).mean()),
                     "unchanged": float((rule_after[ok] == base[ok]).mean())}
    return pd.DataFrame(rows), cands, scales, mono, gbm


def by_scenario(test: Split, cands: dict, names: list[str]) -> pd.DataFrame:
    usable = test.n_obs > 0
    groups = {
        "전체": usable,
        "사용 속도 변화 있음": usable & test.flags["shift"],
        "사용 속도 변화 없음": usable & ~test.flags["shift"],
        "쓴 날 위주로 기록": usable & test.flags["use_only_logger"],
        "매일 고르게 기록": usable & ~test.flags["use_only_logger"],
        "관측 14일 미만": usable & (test.n_obs < 14),
        "관측 84일 이상": usable & (test.n_obs >= 84),
    }
    rows = []
    for gname, m in groups.items():
        row = {"상황": gname, "사례 수": int(m.sum())}
        for n in names:
            row[n] = objective(cands[n][m], test.truth[m], test.ing[m])
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- E4
def e4_learning_curve(dev: Split, test: Split, gbm_params: dict, Xd, Xt, base_obj: float, reps: int = 3):
    usable = test.n_obs > 0
    households = np.unique(dev.household)
    sizes = [n for n in (10, 25, 50, 100, 200, 400) if n < len(households)] + [len(households)]
    rows = []
    for n in sizes:
        for r in range(reps if n < len(households) else 1):
            pick = np.random.default_rng(100 + r).choice(households, n, replace=False)
            m = np.isin(dev.household, pick)
            model = ml.make_model(gbm_params, seed=r).fit(Xd[m], ml.target([e for e, k in zip(dev.eps, m) if k]))
            p = ml.predict_days(model, Xt)
            scales = fit_scale(dev, est.mean_all, m & (dev.n_obs > 0))
            ps = apply_scale(test, est.mean_all, scales)
            rows.append({"학습 가구 수": n, "반복": r, "학습 사례 수": int(m.sum()),
                         "Gradient Boosting": objective(p[usable], test.truth[usable], test.ing[usable]),
                         "현재 규칙 + 보정계수": objective(ps[usable], test.truth[usable], test.ing[usable]),
                         "현재 규칙(학습 불필요)": base_obj})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- E5
SCENARIOS = {
    "기본 가정": {},
    "사용 속도 변화 잦음(80%)": {"shift_prob": 0.8},
    "기록 습관 양호(쓴 날만 기록 0%, 부재 없음)": {"use_only_logger_prob": 0.0, "absence_every_days": 1e9},
    "쓴 날만 기록하는 사용자 많음(60%)": {"use_only_logger_prob": 0.6},
    "주말 패턴 없음·손님 없음": {"weekend_prob": 0.0, "guest_prob": 0.0},
}


def e5_sensitivity(n_households: int, tuned_fn, family_best: dict, gbm, scales: dict):
    rows = []
    for label, kw in SCENARIOS.items():
        s = Split(label, episodes(simulate(n_households, SENS_SEED, SimConfig(**kw))))
        usable = s.n_obs > 0
        row = {"가정": label, "사례 수": int(usable.sum())}
        preds = {CURRENT: s.rate_days(est.mean_all)}
        for name, fn in family_best.items():
            preds[name] = s.rate_days(fn)
        preds["현재 규칙 + 품목별 보정계수(기본 가정으로 학습)"] = apply_scale(s, est.mean_all, scales)
        preds["Gradient Boosting(기본 가정으로 학습)"] = ml.predict_days(gbm, ml.matrix(s.eps))
        for name, p in preds.items():
            row[name] = objective(p[usable], s.truth[usable], s.ing[usable])
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- E6
MIN_OBS_GRID = (1, 3, 5, 7, 10, 14, 21, 28)
SELF_REPORT_SIGMAS = (0.2, 0.35, 0.5, 0.7, 1.0)


def e6_evidence(dev: Split, test: Split, n_households: int):
    ev = {
        "일별 사용 기록": lambda s: s.rate_days(est.mean_all),
        "확인된 소진 기간": lambda s: s.evidence_days(est.cycle_rate),
        "직접 입력한 한 팩 사용 일수": lambda s: s.evidence_days(est.self_report_rate),
        "구매 간격": lambda s: np.array([est.interval_days(e) for e in s.eps]),
    }
    preds = {k: f(test) for k, f in ev.items()}
    all_avail = np.all([~np.isnan(p) for p in preds.values()], axis=0)
    buckets = {"전체": all_avail, "관측 1~13일": all_avail & (test.n_obs < 14),
               "관측 14~27일": all_avail & (test.n_obs >= 14) & (test.n_obs < 28),
               "관측 28일 이상": all_avail & (test.n_obs >= 28)}
    rows = []
    for b, m in buckets.items():
        row = {"구간": b, "사례 수": int(m.sum())}
        for k, p in preds.items():
            row[k] = objective(p[m], test.truth[m], test.ing[m]) if m.sum() >= 30 else np.nan
        rows.append(row)
    ev_df = pd.DataFrame(rows)

    # 최소 관측 일수: 관측이 m일 미만이면 소진 기간·직접 입력을 먼저 쓴다(기본 가정).
    tune_rows = []
    for split in (dev, test):
        usable = split.n_obs > 0
        for m in MIN_OBS_GRID:
            p = np.array([policy_days(e, m) for e in split.eps])
            short = usable & (split.n_obs < 14)
            tune_rows.append({"데이터": split.name, "최소 관측 일수": m,
                              "objective(전체)": objective(p[usable], split.truth[usable], split.ing[usable]),
                              "objective(관측 14일 미만)": objective(p[short], split.truth[short], split.ing[short])})
    tune_df = pd.DataFrame(tune_rows)

    # 직접 입력의 정확도는 모른다. 오차(로그 표준편차)를 바꿔 개발용 가구에서 다시 고른다.
    sens_rows = []
    for sigma in SELF_REPORT_SIGMAS:
        s = Split(f"σ={sigma}", episodes(simulate(n_households, DEV_SEED, SimConfig(self_report_sigma=sigma))))
        u = s.n_obs > 0
        objs = {m: objective(np.array([policy_days(e, m) for e in s.eps])[u], s.truth[u], s.ing[u])
                for m in MIN_OBS_GRID}
        sens_rows.append({"직접 입력 오차 σ": sigma, "대략적 오차 배수": round(math.exp(sigma), 2)}
                         | {f"m={m}": v for m, v in objs.items()}
                         | {"최적 m": min(objs, key=objs.get)})
    sens_df = pd.DataFrame(sens_rows)

    # 측정값(확인된 소진 기간)만 앞세우는 변형은 직접 입력 정확도와 무관하다.
    usable = test.n_obs > 0
    current = np.array([policy_days(e, 1) for e in test.eps])
    cyc_rows = []
    for m in (7, 14, 28):
        p = np.array([policy_days(e, m, sources=("cycle",)) for e in test.eps])
        point, lo, hi = bootstrap_diff(current[usable], p[usable], test.truth[usable], test.ing[usable],
                                       test.household[usable])
        cyc_rows.append({"최소 관측 일수": m, "바뀐 예측 비율": float((p[usable] != current[usable]).mean()),
                         "현재 대비 차이": point, "차이 95% 하한": lo, "차이 95% 상한": hi})
    cyc_df = pd.DataFrame(cyc_rows)

    # 채택 규칙: σ가 0.7(오차 약 2배)까지 어느 경우에도 현재(m=1)보다 나빠지지 않는 가장 큰 m.
    robust = [m for m in MIN_OBS_GRID
              if all(r[f"m={m}"] <= r["m=1"] + 1e-12 for r in sens_rows if r["직접 입력 오차 σ"] <= 0.7)]
    adopted = max(robust) if robust else 1
    return ev_df, tune_df, sens_df, cyc_df, adopted


# ---------------------------------------------------------------- E7
def e7_interval(dev: Split, test: Split):
    rows = []
    for split in (dev, test):
        has_next = ~np.isnan(split.next_gap)
        for k in (2, 3, 4, 5, 6):
            for stat in ("median", "mean"):
                p = np.array([est.interval_days(e, k, stat) for e in split.eps])
                m = has_next & ~np.isnan(p)
                err = p[m] - split.next_gap[m]
                rows.append({"데이터": split.name, "최소 구매 횟수": k, "통계": stat,
                             "적용률": float(m.sum() / has_next.sum()), "MAE(일)": float(np.abs(err).mean()),
                             "편향(일)": float(err.mean()),
                             "오차율": float(np.abs(err).sum() / split.next_gap[m].sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- E8
BUFFER_POLICIES = (
    [("고정 일수", s) for s in (0, 1, 2, 3, 4, 5, 7, 10)]
    + [("예상 기간 비례", b) for b in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)]
    + [("사용량 변동 비례", z) for z in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)]
)


def buffer_days(kind: str, value: float, pred: np.ndarray, s: Split) -> np.ndarray:
    if kind == "고정 일수":
        return np.full(len(pred), float(value))
    if kind == "예상 기간 비례":
        return np.floor(value * np.nan_to_num(pred) + est.EPS)
    # 안전재고 공식: z × 일별 사용량 표준편차 × √(예상 일수) ÷ 하루 사용량
    out = np.zeros(len(pred))
    for i, e in enumerate(s.eps):
        r = est.mean_all(e.obs_days, e.obs_use, e.t)
        sd = est.obs_std(e)
        if r and sd is not None and not math.isnan(pred[i]):
            out[i] = math.ceil(value * sd * math.sqrt(pred[i]) / r - est.EPS)
    return out


def e8_buffer(dev: Split, test: Split):
    rows = []
    for split in (dev, test):
        pred = split.rate_days(est.mean_all)
        usable = (split.n_obs > 0) & ~np.isnan(pred)
        for kind, value in BUFFER_POLICIES:
            buf = buffer_days(kind, value, pred, split)
            per = {g: buffer_outcome(pred[usable & (split.ing == g)], split.truth[usable & (split.ing == g)],
                                     LEAD_DAYS, buf[usable & (split.ing == g)]) for g in ING}
            row = {"데이터": split.name, "방식": kind, "값": value,
                   "품절률(품목 평균)": float(np.mean([per[g]["stockout"] for g in ING])),
                   "품절률(최대 품목)": float(np.max([per[g]["stockout"] for g in ING])),
                   "조기 비율(품목 평균)": float(np.mean([
                       np.nanmean(np.maximum(0, split.truth[usable & (split.ing == g)]
                                  - np.maximum(0, pred[usable & (split.ing == g)] - LEAD_DAYS
                                               - buf[usable & (split.ing == g)]))
                                  / split.truth[usable & (split.ing == g)]) for g in ING]))}
            for g in ING:
                row[f"{g} 품절률"] = per[g]["stockout"]
                row[f"{g} 조기 일수"] = per[g]["early_days"]
                row[f"{g} 품절 시 부족 일수"] = per[g]["short_days"]
            rows.append(row)
    df = pd.DataFrame(rows)
    dev_rows = df[(df["데이터"] == dev.name) & (df["품절률(최대 품목)"] <= STOCKOUT_TARGET)]
    chosen = dev_rows.sort_values("조기 비율(품목 평균)").iloc[0]
    return df, (chosen["방식"], float(chosen["값"]))


# ---------------------------------------------------------------- 실행
def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parents[2]).stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--households", type=int, default=400, help="개발·평가 세트 각각의 가구 수")
    ap.add_argument("--quick", action="store_true", help="가구 120개로 빠르게 확인")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    n = 120 if args.quick else args.households
    args.out.mkdir(parents=True, exist_ok=True)
    clock = time.time()

    def log(msg):
        print(f"[{time.time() - clock:6.1f}s] {msg}", flush=True)

    dev = Split("개발", episodes(simulate(n, DEV_SEED)))
    test = Split("평가", episodes(simulate(n, TEST_SEED)))
    log(f"가구 {n}개씩: 개발 사례 {len(dev.eps)}건, 평가 사례 {len(test.eps)}건")

    e1, grid_best, tuned_key = e1_rate_tuning(dev)
    e1.to_csv(args.out / "e1_rate_tuning.csv", index=False, encoding="utf-8-sig")
    by_key = {r.key: r for r in est.tuning_grid()}
    log(f"E1 튜닝 최적: {tuned_key}")
    e2 = e2_rounding(dev, by_key[tuned_key].fn)
    e2.to_csv(args.out / "e2_rounding.csv", index=False, encoding="utf-8-sig")

    Xd, Xt = ml.matrix(dev.eps), ml.matrix(test.eps)
    gbm_params, cv_log = ml.tune(dev.eps, Xd)
    pd.DataFrame(cv_log).to_csv(args.out / "e3_gbm_cv.csv", index=False, encoding="utf-8-sig")
    log(f"GBM 교차검증 최적: {gbm_params}")
    e3, cands, scales, mono, gbm = e3_compare(dev, test, grid_best, tuned_key, gbm_params, Xd, Xt)
    e3.to_csv(args.out / "e3_model_comparison.csv", index=False, encoding="utf-8-sig")
    scen_names = [CURRENT] + [k for k in grid_best["key"] if k != CURRENT] + [
        "구매 시 잔량 차분", "현재 규칙 + 품목별 보정계수", "Gradient Boosting"]
    e3s = by_scenario(test, cands, scen_names)
    e3s.to_csv(args.out / "e3_by_scenario.csv", index=False, encoding="utf-8-sig")
    log("E3 모델 비교 완료")

    usable = test.n_obs > 0
    base_obj = objective(cands[CURRENT][usable], test.truth[usable], test.ing[usable])
    e4 = e4_learning_curve(dev, test, gbm_params, Xd, Xt, base_obj)
    e4.to_csv(args.out / "e4_learning_curve.csv", index=False, encoding="utf-8-sig")
    log("E4 학습 곡선 완료")

    family_best = {k: by_key[k].fn for k in grid_best["key"] if k != CURRENT}
    e5 = e5_sensitivity(n, by_key[tuned_key].fn, family_best, gbm, scales)
    e5.to_csv(args.out / "e5_sensitivity.csv", index=False, encoding="utf-8-sig")
    log("E5 민감도 완료")

    e6, e6_tune, e6_sens, e6_cyc, min_obs = e6_evidence(dev, test, n)
    e6.to_csv(args.out / "e6_evidence.csv", index=False, encoding="utf-8-sig")
    e6_tune.to_csv(args.out / "e6_min_obs.csv", index=False, encoding="utf-8-sig")
    e6_sens.to_csv(args.out / "e6_min_obs_by_self_report_error.csv", index=False, encoding="utf-8-sig")
    e6_cyc.to_csv(args.out / "e6_cycles_only.csv", index=False, encoding="utf-8-sig")
    log(f"E6 근거 비교 완료, 채택 최소 관측 일수 {min_obs}")

    e7 = e7_interval(dev, test)
    e7.to_csv(args.out / "e7_interval.csv", index=False, encoding="utf-8-sig")
    e8, buffer_choice = e8_buffer(dev, test)
    e8.to_csv(args.out / "e8_buffer.csv", index=False, encoding="utf-8-sig")
    log(f"E8 여유일 선택: {buffer_choice}")

    decision = {
        "commit": git_commit(), "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
        "households_per_split": n, "seeds": {"dev": DEV_SEED, "test": TEST_SEED, "sensitivity": SENS_SEED},
        "episodes": {"dev": len(dev.eps), "test": len(test.eps)},
        "rate_estimator": tuned_key, "gbm_params": gbm_params, "scales": scales, "monotonicity": mono,
        "min_obs_days_adopted": min_obs, "lead_days": LEAD_DAYS, "stockout_target": STOCKOUT_TARGET,
        "buffer_policy": {"kind": buffer_choice[0], "value": buffer_choice[1]},
    }
    (args.out / "decision.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")

    from . import charts
    charts.rate_tuning(e1, args.out / "fig1_rate_tuning.png")
    charts.model_comparison(e3, args.out / "fig2_model_comparison.png")
    charts.learning_curve(e4, args.out / "fig3_learning_curve.png")
    charts.buffer_tradeoff(e8, buffer_choice, STOCKOUT_TARGET, args.out / "fig4_buffer_tradeoff.png")
    from . import summary
    summary.write(args.out)
    log(f"완료: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
