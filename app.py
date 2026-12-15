from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from io import StringIO
from pathlib import Path
import sys

import streamlit as st

from repurchase.csv_io import decimal_rate, parse_quantity, read_cases, write_results
from repurchase.model import TUNED_SAFETY_RATIO, predict
from repurchase.types import InputError

ROOT = Path(__file__).resolve().parent
try:
    import mealfit_expiry  # noqa: F401
except ImportError:  # pip install -e . 없이 실행할 때
    sys.path.insert(0, str(ROOT / "src"))

from linkage import BASIS_MAX, BASIS_MIN, compare_dates, storage_side  # noqa: E402
from mealfit_expiry import load_ruleset  # noqa: E402


SAMPLE = Path(__file__).parent / "fixtures" / "mealfit_synthetic_usage_history_v1.csv"
BASIS_LABELS = {
    "USAGE_HISTORY": "일별 사용 이력",
    "ZERO_USAGE": "관측 기간 사용량 0",
    "CONFIRMED_CYCLE": "확인된 소진 주기",
    "SELF_REPORTED": "직접 입력한 한 팩 사용 기간",
    "PURCHASE_INTERVAL": "같은 수량의 구매 간격",
    "INSUFFICIENT_HISTORY": "기록 부족",
}

LOCATIONS = {"모름": "UNKNOWN", "냉장": "FRIDGE", "냉동": "FREEZER", "실온": "PANTRY"}
CONDITION = {"미확인": None, "해당함": True, "해당 안 함": False}
STARTED = {"미확인": None, "예 (구매 직후)": True, "아니오": False}
BASES = {"권장 날짜 (범위의 최소 기간)": BASIS_MIN, "범위의 최대 기간": BASIS_MAX}


@st.cache_resource
def get_ruleset():
    return load_ruleset()


def render_storage_link(selected, request) -> None:
    """선택한 품목의 소진일과 권장 보관 날짜를 나란히 보여 준다. 두 모델은 각자 호출하고 서로 바꾸지 않는다."""
    st.subheader("보관 날짜와 함께 보기")
    case_key = request.case_id
    top = st.columns(4)
    location = top[0].selectbox("보관 장소", list(LOCATIONS), key=f"link_loc_{case_key}",
                                help="냉장을 기본으로 가정하지 않습니다. 직접 고르세요.")
    condition = top[1].selectbox("조건 확인", list(CONDITION), key=f"link_cond_{case_key}",
                                 help="보관 기준에 적힌 상태·조건에 해당하는지 확인합니다.")
    started = top[2].selectbox("구매 직후 보관", list(STARTED), key=f"link_start_{case_key}")
    basis = top[3].selectbox("비교에 쓸 보관 날짜", list(BASES), key=f"link_basis_{case_key}")
    side = storage_side(get_ruleset(), request.ingredient, request.receipt_name or request.ingredient,
                        request.date, request.date, LOCATIONS[location], CONDITION[condition],
                        STARTED[started], BASES[basis])
    view = compare_dates(selected.depletion_date, side)
    left, right = st.columns(2)
    left.metric("예상 소진일 (재구매 모델)", selected.depletion_date.isoformat() if selected.depletion_date else "—", border=True)
    right.metric("권장 보관 날짜 (보관 모델)", side.storage_date.isoformat() if side.storage_date else "—", border=True)
    if view.verdict == "LATE":
        st.warning(view.text, icon="⚠️")
    elif view.verdict == "OK":
        st.success(view.text)
    else:
        st.info(view.text)
    if side.result is not None and side.result.conditions:
        with st.expander("보관 기준 조건"):
            st.markdown("\n".join(f"- {line}" for line in side.result.conditions))


def render_repurchase() -> None:
    st.title("식재료 소진·재구매 예측")
    upload = st.sidebar.file_uploader("사용 이력 CSV", type=["csv"])
    raw = upload.getvalue() if upload is not None else SAMPLE.read_bytes()
    st.sidebar.caption(upload.name if upload is not None else "달걀·간장·설탕 가상 데이터")
    cases = read_cases(StringIO(raw.decode("utf-8-sig"), newline=""))
    by_id = {c.request.case_id: c for c in cases}
    case_id = st.sidebar.selectbox(
        "예측할 사례", list(by_id),
        format_func=lambda key: f"{by_id[key].request.ingredient} · {key}",
    )
    tuned_percent = int(TUNED_SAFETY_RATIO * 100)
    safety_percent = st.sidebar.number_input(
        "안전 여유 (예상 기간 대비 %)", min_value=0, max_value=90, value=tuned_percent, step=5,
        help=f"기본 {tuned_percent}%. 비교·튜닝 실험에서 권장일을 따랐을 때의 품절률이 품목별 10% 이하가 된 "
             "값입니다. 0이면 여유 없이 '소진일 - 미리 장볼 일수'로 계산합니다.",
    )
    safety_ratio = Fraction(int(safety_percent), 100)
    source_key = sha256(raw).hexdigest()
    if st.session_state.get("repurchase_source") != source_key:
        st.session_state.repurchase_source = source_key
        st.session_state.repurchase_stocks = {}
    overrides = st.session_state.repurchase_stocks
    request = by_id[case_id].request
    st.header(request.receipt_name or request.ingredient)
    st.caption(f"{request.user_id}  ·  {request.ingredient}  ·  기준일 {request.date} 마감")
    previous = overrides.get(case_id, request.stock_before_qty)
    text = st.text_input(
        f"구매 직전 잔량 ({request.unit})", value="" if previous is None else str(previous),
        placeholder="잔량 미상", key=f"stock-{source_key}-{case_id}",
        help="빈칸은 잔량 미상입니다. 숫자를 바꾸면 구매 직후 재고와 날짜를 다시 계산합니다.",
    )
    try:
        overrides[case_id] = parse_quantity(text)
    except ValueError as exc:
        st.error(f"구매 직전 잔량: {exc}")
        return

    results = []
    for case in cases:
        item = case.request
        if item.case_id in overrides:
            item = replace(item, stock_before_qty=overrides[item.case_id])
        results.append(predict(case.history, item, safety_ratio))
    selected = next(row for row in results if row.case_id == case_id)
    columns = st.columns(3)
    for column, label, day in zip(
        columns, ("예상 소진일", "권장 재구매일", "구매 간격 예상일"),
        (selected.depletion_date, selected.recommended_buy_date, selected.interval_buy_date),
    ):
        column.metric(label, day.isoformat() if day else "—", border=True)
    st.subheader("계산 근거")
    stock = f"{selected.stock_qty} {request.unit}" if selected.stock_qty is not None else "미상"
    rate = selected.daily_usage_qty
    speed = f"{decimal_rate(rate):.6g} {request.unit}/일" if rate is not None else "미상"
    st.write(f"{BASIS_LABELS[selected.basis]}  ·  구매 직후 재고 {stock}  ·  하루 사용량 {speed}")
    if selected.safety_days:
        st.caption(f"권장 재구매일에 안전 여유 {selected.safety_days}일을 더 반영했습니다(예상 기간의 {safety_percent}%, 내림).")
    if selected.observed_days:
        st.caption(f"{selected.observed_days}일 동안 총 {selected.observed_usage_qty} {request.unit} 사용")
    elif selected.basis == "PURCHASE_INTERVAL":
        st.caption(f"같은 수량을 구매한 {selected.comparable_purchase_count}개 날짜의 간격으로 계산했습니다.")
    elif selected.basis == "SELF_REPORTED":
        st.caption(f"직접 입력한 한 팩 사용 기간은 {request.reported_pack_days}일입니다.")
    elif selected.basis == "INSUFFICIENT_HISTORY":
        st.caption("사용 기록이나 한 팩을 사용하는 데 걸리는 기간이 필요합니다.")

    render_storage_link(selected, request)

    st.subheader("전체 사례")
    st.dataframe([{
        "사례": row.case_id,
        "품목": by_id[row.case_id].request.ingredient,
        "예측 근거": BASIS_LABELS[row.basis],
        "예상 소진일": row.depletion_date,
        "권장 재구매일": row.recommended_buy_date,
        "구매 간격 예상일": row.interval_buy_date,
    } for row in results], hide_index=True)
    output = StringIO(newline="")
    write_results(output, results)
    st.download_button("전체 결과 CSV 다운로드", output.getvalue().encode("utf-8-sig"),
                       file_name="actual_repurchase.csv", mime="text/csv")


def render_repurchase_page() -> None:
    try:
        render_repurchase()
    except (InputError, UnicodeError, OSError, ArithmeticError) as exc:
        st.error(f"예측할 수 없습니다. {exc}")


def main() -> None:
    """전체 시연: 소개 · 보관 모델 · 재구매·연동 · 실험 결과 · OCR. 각 화면은 기존 모델을 그대로 호출한다."""
    st.set_page_config(page_title="MealFit 밀핏", layout="wide")
    sys.path.insert(0, str(ROOT / "app"))
    import showcase
    import streamlit_app

    pages = [
        st.Page(showcase.render_home, title="소개·핵심 성과", default=True),
        st.Page(lambda: streamlit_app.main(configure=False), title="권장 보관 날짜", url_path="storage"),
        st.Page(render_repurchase_page, title="재구매·연동", url_path="repurchase"),
        st.Page(showcase.render_models, title="모델 선택·실험", url_path="models"),
        st.Page(showcase.render_ocr, title="영수증 OCR", url_path="ocr"),
    ]
    st.navigation(pages).run()


if __name__ == "__main__":
    main()
