"""보고서용 정적 그림(PNG). 색은 범주 팔레트 1~3번(파랑·주황·청록)을 고정 순서로 쓴다."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b3b3b3"


def _style():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for font in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"):
        if font in names:
            plt.rcParams["font.family"] = font
            break
    plt.rcParams.update({
        "axes.unicode_minus": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
    })


def _title(ax, title, subtitle):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=22 + 13 * subtitle.count("\n"), fontweight="bold")
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")


def rate_tuning(e1: pd.DataFrame, path: Path):
    _style()
    o = e1[e1["품목"] == "전체(품목 평균)"]
    current = float(o.loc[o["key"] == "전체 평균(현재)", "objective"].iloc[0])
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for family, color, marker, label in (("최근 기록 K일 평균", BLUE, "o", "최근 기록 K일 평균(K일)"),
                                         ("지수 가중 평균", ORANGE, "s", "지수 가중 평균(반감기 일)")):
        d = o[o["방법"] == family].copy()
        d["x"] = d["값"].astype(float)
        d = d.sort_values("x")
        ax.plot(d["x"], d["objective"] * 100, color=color, lw=2, marker=marker, ms=6,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
    ax.axhline(current * 100, color=INK2, lw=1.2, ls="--", label=f"현재 규칙(전체 기록 평균) {current * 100:.1f}%")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks([7, 14, 28, 56, 112, 140])
    ax.set_xticklabels(["7", "14", "28", "56", "112", "140"])
    ax.set_xlabel("평균에 쓰는 기간(일)")
    ax.set_ylabel("오차율(%) · 낮을수록 좋음")
    ax.set_xlim(6, 170)
    _title(ax, "기간을 짧게 잡을수록 오차가 커졌다",
           "개발용 가구의 소진일 오차율(품목 평균). 하루 사용량이 들쭉날쭉해 긴 평균이 유리하다.")
    fig.savefig(path)
    plt.close(fig)


def model_comparison(e3: pd.DataFrame, path: Path):
    _style()
    o = e3[e3["품목"] == "전체(품목 평균)"].copy()
    o = o.sort_values("objective", ascending=False)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    colors = [BLUE if n == "전체 평균(현재)" else (MUTED if n.startswith("오라클") else "#7aa9e8")
              for n in o["후보"]]
    y = np.arange(len(o))
    ax.barh(y, o["objective"] * 100, color=colors, height=0.62, edgecolor="white", linewidth=2)
    for yi, (_, row) in zip(y, o.iterrows()):
        note = f"{row['objective'] * 100:.1f}%"
        if row["후보"] != "전체 평균(현재)" and not row["후보"].startswith("오라클"):
            same = row["차이 95% 하한"] <= 0 <= row["차이 95% 상한"]
            note += f"   현재 대비 {row['현재 대비 차이'] * 100:+.1f}%p" + (" (차이 없음)" if same else "")
        if row["coverage"] < 0.95:
            note += f", 날짜를 낸 비율 {row['coverage'] * 100:.0f}%"
        ax.text(row["objective"] * 100 + 0.6, yi, note, va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(o["후보"], fontsize=9)
    ax.set_xlabel("오차율(%) · 낮을수록 좋음")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, float(o["objective"].max()) * 100 * 1.9)
    n = int(o.loc[o["후보"] == "전체 평균(현재)", "n"].iloc[0])
    _title(ax, "학습이 필요 없는 방법은 현재 규칙과 같거나 더 나빴다",
           f"현재 규칙이 날짜를 낸 평가용 구매 {n:,}건 기준. 회색은 미래를 아는 참고 상한.\n"
           "현재 대비 차이는 같은 사례끼리 비교(가구 단위 부트스트랩 95%).")
    fig.savefig(path)
    plt.close(fig)


def learning_curve(e4: pd.DataFrame, path: Path):
    _style()
    g = e4.groupby("학습 가구 수").agg(gb=("Gradient Boosting", "mean"), lo=("Gradient Boosting", "min"),
                                     hi=("Gradient Boosting", "max"), cases=("학습 사례 수", "mean"))
    rule = float(e4["현재 규칙(학습 불필요)"].iloc[0])
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = g.index.values
    ax.fill_between(x, g["lo"] * 100, g["hi"] * 100, color=ORANGE, alpha=0.18, lw=0)
    ax.plot(x, g["gb"] * 100, color=ORANGE, lw=2, marker="o", ms=5, markeredgecolor="white",
            markeredgewidth=1.5)
    ax.axhline(rule * 100, color=BLUE, lw=2, ls="--")
    ax.text(x[-1], rule * 100 + 0.6, "현재 규칙(학습 데이터 불필요)", color=INK, fontsize=9, ha="right", va="bottom")
    ax.annotate("Gradient Boosting(가구 간 학습)", (x[0], g["gb"].iloc[0] * 100), xytext=(10, -4),
                textcoords="offset points", ha="left", va="top", fontsize=9, color=INK)
    # 곡선이 오른쪽 아래로 내려가므로 첫 점은 위, 나머지는 선이 없는 왼쪽 아래에 사례 수를 적는다.
    for i, (xi, c, v) in enumerate(zip(x, g["cases"], g["gb"])):
        off, ha, va = ((0, 8), "center", "bottom") if i == 0 else ((-5, -5), "right", "top")
        ax.annotate(f"{c:,.0f}건", (xi, v * 100), xytext=off, textcoords="offset points", ha=ha, va=va,
                    fontsize=8, color=INK2)
    ax.set_ylim(bottom=float(g["lo"].min()) * 100 - 1.2)  # 마지막 점 아래 사례 수가 축에 닿지 않게
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in x])
    ax.set_xlabel("학습에 쓴 가구 수(점 위 숫자는 정답이 있는 구매 사례 수)")
    ax.set_ylabel("오차율(%) · 낮을수록 좋음")
    _title(ax, "머신러닝은 정답 데이터가 수백 건 쌓인 뒤에야 규칙을 앞선다",
           "평가용 가구 기준. 띠는 학습 가구를 다르게 뽑은 3회의 범위.")
    fig.savefig(path)
    plt.close(fig)


def buffer_tradeoff(e8: pd.DataFrame, chosen: tuple[str, float], target: float, path: Path):
    _style()
    d = e8[e8["데이터"] == "평가"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for kind, color, marker, label in (("고정 일수", BLUE, "o", "고정 일수(0~10일)"),
                                       ("예상 기간 비례", ORANGE, "s", "예상 기간 비례(5~50%)"),
                                       ("사용량 변동 비례", AQUA, "^", "사용량 변동 비례(z 0.25~2)")):
        k = d[d["방식"] == kind].sort_values("품절률(품목 평균)")
        ax.plot(k["품절률(품목 평균)"] * 100, k["조기 비율(품목 평균)"] * 100, color=color, lw=2, marker=marker,
                ms=6, markeredgecolor="white", markeredgewidth=1.5, label=label)
    base = d[(d["방식"] == "고정 일수") & (d["값"] == 0)].iloc[0]
    pick = d[(d["방식"] == chosen[0]) & (np.isclose(d["값"], chosen[1]))].iloc[0]
    # 라벨은 선이 지나지 않는 빈 곳(현재: 왼쪽 위, 제안: 아래)에 두고 가는 선으로 점과 잇는다.
    for row, text, off in ((base, "현재\n하루 전 권장, 여유 없음", (-30, 52)),
                           (pick, f"제안\n예상 기간의 {chosen[1]:.0%}", (-14, -62))):
        xy = (row["품절률(품목 평균)"] * 100, row["조기 비율(품목 평균)"] * 100)
        ax.scatter(*xy, s=110, facecolor="none", edgecolor=INK, lw=1.5, zorder=5)
        ax.annotate(text, xy, xytext=off, textcoords="offset points", fontsize=9, color=INK, ha="center",
                    va="center", fontweight="bold", linespacing=1.4,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkA=2, shrinkB=7))
    ax.axvline(target * 100, color=INK2, lw=1, ls=":")
    ax.text(target * 100 + 0.4, 21, f"품절 {target:.0%} 목표", fontsize=8.5, color=INK2, va="bottom")
    ax.set_xlabel("권장일을 따랐는데 그 전에 다 떨어진 비율(%)")
    ax.set_ylabel("미리 산 기간 ÷ 실제 소진 기간(%)")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    _title(ax, "같은 품절률이면 '예상 기간 비례' 여유가 가장 덜 일찍 사게 한다",
           "평가용 가구, 미리 장볼 일수 1일. 왼쪽 아래로 갈수록 좋다.")
    fig.savefig(path)
    plt.close(fig)
