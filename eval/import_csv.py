"""기획자가 스프레드시트로 작성한 정답 CSV를 평가용 JSONL로 바꾼다.

    python eval/import_csv.py 정답.csv --out eval/data/test/real-2026-12.jsonl
    python eval/evaluate.py

열 형식은 eval/templates/real_receipts_template.csv를 따른다(UTF-8, 엑셀 저장 시 'CSV UTF-8').
값은 화면에 쓰는 한국어 표기를 그대로 받는다. 변환 결과는 evaluate.py의 데이터 검사
(영수증 단위 분리, 줄 번호, 정답 날짜와 상태의 일치, 기준표 버전)를 통과해야 저장된다.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from mealfit_expiry import Ruleset, load_ruleset  # noqa: E402
from mealfit_expiry.dates import DateFormatError, parse_iso_date  # noqa: E402

from eval.evaluate import DatasetError, load_rows  # noqa: E402

COLUMNS = ("영수증ID", "구분", "출처", "구매일", "기준일", "줄번호", "원문", "보관장소", "조건확인", "구매직후보관",
           "보관시작일", "표시기한", "표시종류", "정답표준명", "정답상태", "정답날짜", "정답사유", "메모")
SPLIT = {"dev": "dev", "개발": "dev", "test": "test", "평가": "test"}
ORIGIN = {"real": "real", "실제": "real", "synthetic": "synthetic", "합성": "synthetic"}
LOCATION = {"냉장": "FRIDGE", "냉동": "FREEZER", "실온": "PANTRY", "모름": "UNKNOWN", "": "UNKNOWN",
            "FRIDGE": "FRIDGE", "FREEZER": "FREEZER", "PANTRY": "PANTRY", "UNKNOWN": "UNKNOWN"}
TRISTATE = {"": None, "미확인": None, "해당함": True, "예": True, "y": True, "yes": True, "true": True,
            "해당 안 함": False, "아니오": False, "n": False, "no": False, "false": False}
KIND = {"": "UNKNOWN", "모름": "UNKNOWN", "소비기한": "USE_BY", "유통기한": "SELL_BY", "품질유지기한": "BEST_BEFORE",
        "USE_BY": "USE_BY", "SELL_BY": "SELL_BY", "BEST_BEFORE": "BEST_BEFORE", "UNKNOWN": "UNKNOWN"}
STATUS = {"권장 날짜": "RECOMMENDED_DATE", "제품 표시": "LABEL_DATE", "안내": "GUIDANCE_ONLY",
          "재료 확인 필요": "NEEDS_INGREDIENT", "입력 필요": "NEEDS_INPUT", "해당 조건 기준 없음": "NO_RULE_FOR_CONDITION",
          "입력 수정 필요": "INVALID_INPUT"}
STATUS.update({v: v for v in list(STATUS.values())})
DEFAULT_REASON = {"RECOMMENDED_DATE": "RULE_APPLIED", "LABEL_DATE": "LABEL_DATE_PROVIDED",
                  "NEEDS_INGREDIENT": "INGREDIENT_UNMATCHED"}


class ImportError_(ValueError):
    pass


def convert(rows: list[dict[str, str]], ruleset: Ruleset) -> list[dict]:
    missing = [c for c in COLUMNS if rows and c not in rows[0]]
    if missing:
        raise ImportError_(f"필수 열이 없습니다: {missing}")
    by_name = {i.name: i.ingredient_id for i in ruleset.table.ingredients.values()}
    out = []
    for number, row in enumerate(rows, start=2):  # 1행은 머리글
        cell = {k: (row.get(k) or "").strip() for k in COLUMNS}
        if not any(cell.values()):
            continue
        try:
            out.append(_convert_row(cell, ruleset, by_name))
        except (KeyError, ValueError, DateFormatError) as error:
            raise ImportError_(f"{number}행 ({cell['영수증ID']} #{cell['줄번호']} {cell['원문']}): {error}") from None
    return out


def _pick(table: dict, value: str, column: str):
    key = value if value in table else value.lower()
    if key not in table:
        raise ValueError(f"'{column}' 값 '{value}'을(를) 알 수 없습니다. 가능한 값: {sorted(k for k in table if k)}")
    return table[key]


def _date(value: str, column: str) -> str | None:
    if not value:
        return None
    try:
        return parse_iso_date(value.replace("/", "-").replace(".", "-")).isoformat()
    except DateFormatError:
        raise ValueError(f"'{column}' 날짜 '{value}'는 YYYY-MM-DD 형식이어야 합니다") from None


def _convert_row(cell: dict[str, str], ruleset: Ruleset, by_name: dict[str, int]) -> dict:
    if not cell["영수증ID"] or not cell["원문"]:
        raise ValueError("영수증ID와 원문은 비울 수 없습니다")
    data_input: dict = {"storage_location": _pick(LOCATION, cell["보관장소"], "보관장소")}
    for column, key in (("조건확인", "condition_confirmed"), ("구매직후보관", "storage_started_on_purchase")):
        value = _pick(TRISTATE, cell[column], column)
        if value is not None:
            data_input[key] = value
    if anchor := _date(cell["보관시작일"], "보관시작일"):
        data_input["anchor_date"] = anchor
    if cell["표시기한"]:
        # 표시 기한 원문은 형식이 틀려도 그대로 둔다(입력 오류를 정답으로 둘 수 있게).
        data_input["label_date"] = cell["표시기한"]
        data_input["label_date_kind"] = _pick(KIND, cell["표시종류"], "표시종류")

    name = cell["정답표준명"]
    if not name or name in ("없음", "-"):
        gold_id = None
    elif name.isdigit():
        gold_id = int(name)
    elif name in by_name:
        gold_id = by_name[name]
    else:
        raise ValueError(f"정답표준명 '{name}'은(는) 59종 표준명이 아닙니다 (없으면 '없음')")

    status = _pick(STATUS, cell["정답상태"], "정답상태")
    reason = cell["정답사유"] or DEFAULT_REASON.get(status)
    if reason is None and status == "GUIDANCE_ONLY" and gold_id is not None:
        reason = ruleset.table.ingredients[gold_id].guidance.type
    if reason is None:
        raise ValueError(f"정답상태 '{cell['정답상태']}'에는 정답사유(reason_code)가 필요합니다")
    gold_date = _date(cell["정답날짜"], "정답날짜")

    return {
        "receipt_id": cell["영수증ID"],
        "split": _pick(SPLIT, cell["구분"], "구분"),
        "origin": _pick(ORIGIN, cell["출처"], "출처"),
        "purchase_date": _date(cell["구매일"], "구매일"),
        "as_of": _date(cell["기준일"], "기준일"),
        "line_no": int(cell["줄번호"]),
        "raw_text": cell["원문"],
        "input": data_input,
        "gold": {"ingredient_id": gold_id, "status": status, "date": gold_date, "reason_code": reason,
                 "date_allowed": status in ("RECOMMENDED_DATE", "LABEL_DATE")},
        "reference_version": ruleset.reference_version,
        "note": cell["메모"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="eval/data/dev/ 또는 eval/data/test/ 아래 .jsonl")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    ruleset = load_ruleset()
    with args.csv.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    try:
        converted = convert(rows, ruleset)
    except ImportError_ as error:
        print(f"변환 실패: {error}", file=sys.stderr)
        return 1
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in converted)

    # 저장 전에 평가 스크립트와 같은 검사를 통과하는지 확인한다.
    with tempfile.TemporaryDirectory() as tmp:
        probe = Path(tmp) / "probe.jsonl"
        probe.write_text(text, encoding="utf-8")
        try:
            load_rows([probe], ruleset)
        except DatasetError as error:
            print(f"검사 실패: {error}", file=sys.stderr)
            return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8", newline="\n")
    receipts = len({r["receipt_id"] for r in converted})
    print(f"{args.out}: 영수증 {receipts}장, 품목 {len(converted)}건 "
          f"({', '.join(sorted({r['split'] + '/' + r['origin'] for r in converted}))})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
