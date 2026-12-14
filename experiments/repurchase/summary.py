"""reports/의 CSV를 읽어 사람이 읽는 요약(summary.md)을 쓴다."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _table(df: pd.DataFrame, pct: tuple[str, ...] = (), digits: int = 1) -> str:
    def cell(col, v):
        if isinstance(v, float):
            if pd.isna(v):
                return "—"
            if col in pct:
                return f"{v * 100:.{digits}f}%"
            return f"{v:g}" if abs(v - round(v, 2)) < 1e-9 else f"{v:.{digits}f}"
        return str(v)
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(cell(c, v) for c, v in zip(df.columns, row)) + " |\n"
                          for row in df.itertuples(index=False))


def write(out: Path) -> Path:
    d = json.loads((out / "decision.json").read_text(encoding="utf-8"))
    e1 = pd.read_csv(out / "e1_rate_tuning.csv")
    e3 = pd.read_csv(out / "e3_model_comparison.csv")
    e4 = pd.read_csv(out / "e4_learning_curve.csv")
    e6s = pd.read_csv(out / "e6_min_obs_by_self_report_error.csv")
    e7 = pd.read_csv(out / "e7_interval.csv")
    e8 = pd.read_csv(out / "e8_buffer.csv")

    o1 = e1[e1["품목"] == "전체(품목 평균)"].sort_values("objective")
    best = o1.groupby("방법", sort=False).head(1)[["방법", "값", "objective", "coverage"]]
    o3 = e3[e3["품목"] == "전체(품목 평균)"][["후보", "objective", "현재 대비 차이", "차이 95% 하한", "차이 95% 상한", "coverage"]]
    mae = e3[e3["품목"] != "전체(품목 평균)"].pivot(index="후보", columns="품목", values="mae")
    o3 = o3.join(mae, on="후보")
    lc = e4.groupby("학습 가구 수", as_index=False).agg(
        **{"학습 사례 수": ("학습 사례 수", "mean"), "Gradient Boosting": ("Gradient Boosting", "mean"),
           "현재 규칙": ("현재 규칙(학습 불필요)", "mean")})
    t8 = e8[(e8["데이터"] == "평가") & (((e8["방식"] == "고정 일수") & e8["값"].isin([0, 1, 3]))
                                      | ((e8["방식"] == d["buffer_policy"]["kind"])
                                         & (e8["값"].round(3) == round(d["buffer_policy"]["value"], 3))))]
    t8 = t8[["방식", "값", "달걀 품절률", "간장 품절률", "설탕 품절률", "달걀 조기 일수", "간장 조기 일수", "설탕 조기 일수"]]
    t7 = e7[e7["데이터"] == "평가"][["최소 구매 횟수", "통계", "적용률", "MAE(일)", "편향(일)"]]

    text = f"""# 재구매 모델 비교·튜닝 실험 요약

- 코드 커밋 `{d['commit']}` · Python {d['python']} · numpy {d['numpy']} · pandas {d['pandas']} · scikit-learn {d['scikit-learn']}
- 가상 가구 {d['households_per_split']}개씩(개발 seed {d['seeds']['dev']}, 평가 seed {d['seeds']['test']}), 구매 사례 개발 {d['episodes']['dev']:,}건 · 평가 {d['episodes']['test']:,}건
- 오차율 = 품목별 (|예상 소진일 - 실제 소진일|의 합 ÷ 실제 소진 기간의 합)의 세 품목 평균. 낮을수록 좋다.

## E1 사용 속도 추정 튜닝(개발) — 방법별 최적값
{_table(best, pct=("objective", "coverage"))}
채택: **{d['rate_estimator']}**

## E3 모델 비교(평가) — 현재 대비 차이는 가구 단위 부트스트랩 95% 구간
{_table(o3, pct=("objective", "현재 대비 차이", "차이 95% 하한", "차이 95% 상한", "coverage"))}
재고만 1.5배로 늘렸을 때 예상 소진일이 당겨진 비율: {', '.join(f"{k} {v['earlier'] * 100:.2f}%" for k, v in d['monotonicity'].items())}

## E4 머신러닝 학습 데이터 양(평가 오차율)
{_table(lc, pct=("Gradient Boosting", "현재 규칙"))}
## E6 관측이 짧을 때 직접 입력을 먼저 쓰는 기준(개발, 직접 입력 오차별)
{_table(e6s, pct=tuple(c for c in e6s.columns if c.startswith("m=")))}
채택 최소 관측 일수: **{d['min_obs_days_adopted']}** (1 = 현재 순서 유지)

## E7 구매 간격 예상일(평가, 실제 다음 구매일 대비)
{_table(t7, pct=("적용률",))}
## E8 권장 재구매일 안전 여유(평가, 미리 장볼 일수 {d['lead_days']}일)
{_table(t8, pct=("달걀 품절률", "간장 품절률", "설탕 품절률"))}
선택: **{d['buffer_policy']['kind']} {d['buffer_policy']['value']}** (개발 데이터에서 품목별 품절률 ≤ {d['stockout_target']:.0%} 중 가장 덜 일찍 사는 값)
"""
    path = out / "summary.md"
    path.write_text(text, encoding="utf-8")
    return path
