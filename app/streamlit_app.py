"""MealFit 권장 보관 날짜 — 기획 검수용 Streamlit 화면 (SDD 6.3).

    streamlit run app/streamlit_app.py

화면은 입력을 모으고 결과를 보여주기만 한다. 모든 판정은 mealfit_expiry.predict_receipt()가 한다.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
try:
    import mealfit_expiry  # noqa: F401
except ImportError:  # pip install -e . 없이 실행할 때
    sys.path.insert(0, str(ROOT / "src"))

from mealfit_expiry import (  # noqa: E402
    DISCLAIMER,
    ExactAliasMatcher,
    ItemInput,
    ReceiptInput,
    Ruleset,
    load_ruleset,
    normalize_text,
    predict_receipt,
    without_overrides,
)
from mealfit_expiry.engine import describe_rule  # noqa: E402
from mealfit_expiry.models import LABEL_KIND_KO  # noqa: E402
from mealfit_expiry.ocr import OcrUnavailable, ReceiptImageError, form_values, load_image, read_receipt  # noqa: E402

LOCATIONS = {"모름": "UNKNOWN", "냉장": "FRIDGE", "냉동": "FREEZER", "실온": "PANTRY"}
CONDITION = {"미확인": None, "해당함": True, "해당 안 함": False}
STARTED = {"미확인": None, "예 (구매 직후)": True, "아니오": False}
LABEL_KINDS = {"모름": "UNKNOWN", "소비기한": "USE_BY", "유통기한": "SELL_BY", "품질유지기한": "BEST_BEFORE"}
AUTO = "자동"
STATUS_KO = {
    "LABEL_DATE": "제품 표시",
    "RECOMMENDED_DATE": "권장 날짜",
    "GUIDANCE_ONLY": "안내",
    "NEEDS_INGREDIENT": "재료 확인 필요",
    "NEEDS_INPUT": "입력 필요",
    "NO_RULE_FOR_CONDITION": "해당 조건 기준 없음",
    "INVALID_INPUT": "입력 수정 필요",
}
UNIT_KO = {"Days": "일", "Weeks": "주", "Months": "개월", "Years": "년"}
EXAMPLE = "유정란 10구\n우유 1L\n들기름\n통감자 1kg\n미등록 상품 A"


@st.cache_resource
def get_ruleset() -> Ruleset:
    return load_ruleset()


@st.cache_resource
def get_matcher(_ruleset: Ruleset) -> ExactAliasMatcher:
    return ExactAliasMatcher(_ruleset.table, _ruleset.aliases)


@st.cache_resource(show_spinner="OCR 모델을 불러오는 중…")
def get_ocr_engine():
    """PaddleOCR 엔진. 설치·모델이 없으면 화면에 안내만 하고 텍스트 입력은 그대로 쓴다."""
    from mealfit_expiry.ocr import PaddleOcrEngine

    return PaddleOcrEngine()


def read_photo() -> None:
    """'사진에서 읽기' 버튼 콜백: 읽은 품목 줄과 구매일을 입력란에 채운다(위젯이 그려지기 전에 실행됨)."""
    photo = st.session_state.get("receipt_photo")
    if photo is None:
        st.session_state["ocr_notes"] = ("warning", ["사진을 먼저 올려 주세요."])
        return
    try:
        result = read_receipt(load_image(photo.getvalue()), get_ocr_engine())
    except (OcrUnavailable, ReceiptImageError) as error:
        st.session_state["ocr_notes"] = ("error", [str(error)])
        return
    values = form_values(result)
    st.session_state["receipt_text"] = values["receipt_text"]
    st.session_state["purchase_date"] = values["purchase_date"]
    st.session_state["ocr_notes"] = ("info", values["notes"])


def override_options(ruleset: Ruleset) -> dict[str, int | None]:
    return {AUTO: None, **{f"{i.ingredient_id}. {i.name}": i.ingredient_id for i in ruleset.table.ingredients.values()}}


def row_key(index: int, raw: str) -> str:
    """원문이 바뀌면 그 행의 입력값을 새로 받도록 원문 해시를 키에 넣는다."""
    return f"{index}-{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:8]}"


def signature(value: object) -> str:
    return hashlib.sha1(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def iso(value: date | None) -> str | None:
    return value.isoformat() if value else None


def render_row(index: int, raw: str, ruleset: Ruleset, matcher: ExactAliasMatcher, overrides: dict) -> ItemInput:
    key = row_key(index, raw)
    auto = matcher.match(normalize_text(raw))
    with st.container(border=True):
        auto_text = auto.ingredient.name if auto.ingredient else "재료 확인 필요"
        st.markdown(f"**{index + 1}. {raw}** — 자동 표준명: `{auto_text}`")
        top = st.columns(4)
        location = top[0].selectbox("보관 장소", list(LOCATIONS), key=f"loc_{key}")
        override = top[1].selectbox("표준명 수정", list(overrides), key=f"ovr_{key}")
        condition = top[2].selectbox("조건 확인", list(CONDITION), key=f"cond_{key}",
                                     help="아래에 보이는 규칙의 상태·보관 조건에 해당하는지 확인합니다.")
        started = top[3].selectbox("구매 직후 보관", list(STARTED), key=f"start_{key}",
                                   help="구매 후 바로 선택한 장소에 보관을 시작했는지 확인합니다.")
        bottom = st.columns(4)
        anchor = bottom[0].date_input("보관 시작일 (구매 직후가 아닐 때)", value=None, key=f"anchor_{key}")
        label = bottom[1].date_input("포장 표시 기한", value=None, key=f"label_{key}")
        kind = bottom[2].selectbox("표시 날짜 종류", list(LABEL_KINDS), key=f"kind_{key}")

        applied_id = overrides[override] if overrides[override] is not None else (
            auto.ingredient.id if auto.ingredient else None)
        _row_hint(bottom[3], ruleset, auto, applied_id, LOCATIONS[location])

    return ItemInput(
        raw_text=raw,
        storage_location=LOCATIONS[location],
        condition_confirmed=CONDITION[condition],
        storage_started_on_purchase=STARTED[started],
        anchor_date=iso(anchor),
        label_date=iso(label),
        label_date_kind=LABEL_KINDS[kind],
        override_ingredient_id=overrides[override],
    )


def _row_hint(column, ruleset: Ruleset, auto, applied_id: int | None, location: str) -> None:
    """조건 확인에 필요한 규칙 문구를 보여준다. 판정은 하지 않는다."""
    if applied_id is None:
        if auto.suggestions:
            column.caption("표준명 후보: " + ", ".join(s.name for s in auto.suggestions))
        return
    ingredient = ruleset.table.ingredients[applied_id]
    if not ingredient.rules:
        column.caption(f"안내 품목: {ingredient.guidance.message}")
        return
    preview = describe_rule(ruleset, applied_id, location)
    if preview is None:
        available = ", ".join(f"{k}" for k, v in LOCATIONS.items() if ingredient.rule_for(v))
        column.caption(f"기준이 있는 보관 장소: {available}")
        return
    with column.popover(f"'{preview.state_label}' 조건 보기 ({preview.range_text})"):
        for line in preview.conditions:
            st.markdown(f"- {line}")


def describe_result(result: dict) -> str:
    status = result["status"]
    if status == "LABEL_DATE":
        return f"{result['date']} (제품 표시 · {LABEL_KIND_KO[result['label_date_kind']]})"
    if status == "RECOMMENDED_DATE":
        rule = result["rule"]
        span = (f"{rule['duration_min']}{UNIT_KO[rule['duration_unit']]}" if rule["duration_min"] == rule["duration_max"]
                else f"{rule['duration_min']}~{rule['duration_max']}{UNIT_KO[rule['duration_unit']]}")
        return f"{result['date']} (권장 · {span} · ~{rule['max_date']} · 기준일 {rule['anchor_date']})"
    return result["message"]


def short_result(result: dict | None) -> str:
    if result is None:
        return "—"
    text = STATUS_KO[result["status"]]
    return f"{text} {result['date']}" if result["date"] else text


def basis(result: dict) -> str:
    parts = []
    if result["rule"]:
        parts.append(result["rule"]["rule_id"])
    elif result["guidance_type"] and result["status"] in ("GUIDANCE_ONLY", "NO_RULE_FOR_CONDITION"):
        parts.append(result["guidance_type"])
    if result["sources"]:
        parts.append(", ".join(s["publisher"] or s["id"] for s in result["sources"]))
    return " / ".join(parts)


def render_results(ruleset: Ruleset, inputs_sig: str) -> None:
    results = st.session_state.get("results")
    if not results:
        return
    st.subheader("③ 예측 결과")
    if st.session_state.get("results_sig") != inputs_sig:
        st.warning("입력이 바뀌었습니다. 아래는 직전 결과입니다. 다시 계산하려면 '예측하기'를 누르세요.", icon="⏳")
    first = st.session_state.get("auto_first") or []
    rows = []
    for index, result in enumerate(results):
        auto_first = first[index] if index < len(first) else None
        rows.append({
            "#": result["line_no"],
            "원문": result["raw_text"],
            "자동 표준명": (result["auto_ingredient"] or {}).get("name", "재료 확인 필요"),
            "첫 자동 판정": short_result(auto_first),
            "적용 표준명": (result["applied_ingredient"] or {}).get("name", "—"),
            "수정": "사용자 수정" if result["is_user_override"] else "",
            "상태": STATUS_KO[result["status"]],
            "날짜 또는 안내": describe_result(result),
            "근거": basis(result),
        })
    st.dataframe(rows, hide_index=True, width="stretch")
    if any(r["status"] == "RECOMMENDED_DATE" for r in results):
        st.info(DISCLAIMER)

    for result in results:
        with st.expander(f"{result['line_no']}. {result['raw_text']} — {STATUS_KO[result['status']]}"):
            st.markdown(f"**{describe_result(result)}**")
            if result["missing_fields"]:
                st.markdown("요청 입력: " + ", ".join(f"`{f}`" for f in result["missing_fields"]))
            if result["suggestions"] and not result["applied_ingredient"]:
                st.markdown("표준명 후보: " + ", ".join(s["name"] for s in result["suggestions"]))
            if result["conditions"]:
                st.markdown("**조건**")
                st.markdown("\n".join(f"- {c}" for c in result["conditions"]))
            if result["rule"] and result["rule"]["limitations"]:
                st.markdown("**한계**")
                st.markdown("\n".join(f"- {c}" for c in result["rule"]["limitations"]))
            if result["sources"]:
                st.markdown("**출처**")
                st.markdown("\n".join(f"- [{s['title'] or s['id']}]({s['url']}) · {s['publisher']}" for s in result["sources"]))
            st.caption(f"정규화: `{result['normalized_text']}` · 식별: {result['match_method']} · "
                       f"{result['reference_version']} / {result['alias_version']}")


def main(configure: bool = True) -> None:
    if configure:
        st.set_page_config(page_title="MealFit 권장 보관 날짜", layout="wide")
    ruleset = get_ruleset()
    matcher = get_matcher(ruleset)
    overrides = override_options(ruleset)
    as_of = st.session_state.setdefault("as_of", date.today().isoformat())

    st.title("MealFit 권장 보관 날짜 예측")
    st.caption(f"기준표 `{ruleset.reference_version}` · 별칭 `{ruleset.alias_version}` · 기준일(오늘) {as_of}")

    st.subheader("① 영수증 입력")
    with st.expander("사진에서 읽기 (OCR)", expanded=False):
        st.caption("영수증 사진(JPEG·PNG)에서 품목 줄과 구매일을 읽어 아래 입력란에 채웁니다. "
                   "사진은 저장하지 않습니다. 읽은 내용은 원본과 비교해 고친 뒤 예측하세요.")
        st.file_uploader("영수증 사진", type=["jpg", "jpeg", "png"], key="receipt_photo")
        st.button("사진에서 읽기", key="read_photo", on_click=read_photo)
    if notes := st.session_state.get("ocr_notes"):
        level, messages = notes
        getattr(st, level)("\n\n".join(messages))
    left, right = st.columns([3, 1])
    text = left.text_area("영수증 품목 (한 줄에 한 품목)", key="receipt_text", height=160, placeholder=EXAMPLE)
    purchase = right.date_input("공통 구매일", value=None, key="purchase_date", help="영수증에 없으면 비워 두세요(미확인).")
    right.button("예시 넣기", key="example", on_click=lambda: st.session_state.update(receipt_text=EXAMPLE))

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    receipt_sig = signature([lines, iso(purchase)])
    if st.session_state.get("receipt_sig") != receipt_sig:
        # 영수증이 바뀌면 첫 자동 판정과 결과를 새로 시작한다.
        st.session_state["receipt_sig"] = receipt_sig
        for name in ("results", "results_sig", "auto_first", "last_receipt"):
            st.session_state.pop(name, None)

    if not lines:
        st.info("영수증 품목을 붙여넣으면 품목별 조건 입력란이 나타납니다.")
        return

    st.subheader("② 품목별 조건")
    items = [render_row(index, raw, ruleset, matcher, overrides) for index, raw in enumerate(lines)]
    receipt = ReceiptInput(items=tuple(items), purchase_date=iso(purchase), as_of=as_of)
    inputs_sig = signature(dataclasses.asdict(receipt))

    if st.button("예측하기", type="primary", key="predict"):
        results = predict_receipt(receipt, ruleset=ruleset)
        st.session_state["results"] = [r.to_dict() for r in results]
        st.session_state["results_sig"] = inputs_sig
        st.session_state["last_receipt"] = dataclasses.asdict(receipt)
        if "auto_first" not in st.session_state:
            st.session_state["auto_first"] = [
                r.to_dict() for r in predict_receipt(without_overrides(receipt), ruleset=ruleset)]

    render_results(ruleset, inputs_sig)


if __name__ == "__main__":
    main()
