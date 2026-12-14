"""합성 평가 데이터 원본 (손으로 작성한 정답).

    python eval/data/synthetic/author.py   # dev.jsonl, test.jsonl 다시 생성

원칙
- 정답 날짜는 모델 코드로 계산하지 않고 기준표 기간을 보고 손으로 적었다(모델과의 순환 방지).
- 정답은 'PRD가 기대하는 이상적인 출력'이다. 본 모델이 맞히지 못하는 항목(브랜드가 붙은 표기 등)도
  정답 표준명을 그대로 적는다.
- dev는 정규화·별칭 조정에 써도 되고, test는 조정에 쓰지 않는다. 영수증 단위로 분리한다.
- 작성자가 모델 개발자와 같으므로 독립 평가셋이 아니다. 실제 영수증 평가는 기획자 자료로 따로 한다.

행 형식: (원문, 장소, 조건확인, 구매직후, 보관시작일, 표시기한, 표시종류, 정답ID, 정답상태, 정답날짜, 정답사유, 메모)
장소: F 냉장 / Z 냉동 / P 실온 / U 모름. 상태: R 권장날짜 / L 표시기한 / G 안내 / I 재료확인 / N 입력요청 /
X 조건기준없음 / V 입력오류
"""
from __future__ import annotations

import json
from pathlib import Path

REFERENCE = "storage-rules-20261202-v2"
LOC = {"F": "FRIDGE", "Z": "FREEZER", "P": "PANTRY", "U": "UNKNOWN"}
STATUS = {"R": "RECOMMENDED_DATE", "L": "LABEL_DATE", "G": "GUIDANCE_ONLY", "I": "NEEDS_INGREDIENT",
          "N": "NEEDS_INPUT", "X": "NO_RULE_FOR_CONDITION", "V": "INVALID_INPUT"}
T, F_ = True, False


def R(raw, loc, gid, day, note="", cond=T, start=T, anchor=None):
    """권장 날짜가 정답인 품목."""
    return (raw, loc, cond, start, anchor, None, None, gid, "R", day, "RULE_APPLIED", note)


def item(raw, loc, gid, status, reason, note="", cond=None, start=None, anchor=None, label=None, kind=None, day=None):
    return (raw, loc, cond, start, anchor, label, kind, gid, status, day, reason, note)


DEV = [
    ("D01", "2026-12-01", "2026-12-02", [
        R("유정란 10구 6,980", "F", 13, "2026-12-22", "PRD 사례 1과 같은 조건"),
        item("서울우유 1L 2,980", "F", 44, "G", "PRODUCT_LABEL", "브랜드가 붙은 우유"),
        item("국산 다진마늘 200g", "F", 49, "G", "PRODUCT_LABEL"),
        item("딸기우유 200ml", "F", None, "I", "INGREDIENT_UNMATCHED", "가공유는 우유로 연결하지 않음"),
        R("두부 300g", "F", 12, "2026-12-08", "1주"),
    ]),
    ("D02", "2026-11-28", "2026-11-29", [
        R("친환경 시금치 1단", "F", 24, "2026-12-01", "3~7일"),
        R("당근 1kg", "F", 29, "2026-12-12", "2~3주"),
        R("양파 3kg/망", "P", 34, "2026-12-28", "실온 1개월"),
        item("토마토케첩 500g", "P", None, "I", "INGREDIENT_UNMATCHED", "가공식품"),
        item("바나나 1송이", "P", 38, "X", "NO_RULE_FOR_LOCATION", "바나나는 냉장 규칙만 있음", cond=T, start=T),
        item("블루베리 125g", "F", 40, "N", "CONDITION_CONFIRMATION_REQUIRED", "조건 미확인"),
    ]),
    ("D03", "2026-01-31", "2026-02-01", [
        R("[국산] 통감자 1kg", "P", 4, "2026-02-28", "PRD 사례 7, 말일 보정"),
        R("사과 4입", "P", 39, "2026-02-21", "실온 3주"),
        R("호두 200g", "F", 41, "2026-10-31", "냉장 9~12개월"),
        R("고구마 1.5kg", "P", 3, "2026-02-14", "2~3주"),
        item("들기름 350ml", "P", 48, "G", "OPENING_DATE_REQUIRED", "구매일을 개봉일로 쓰지 않음", cond=T, start=T),
    ]),
    ("D04", None, "2026-12-10", [
        item("계란 30구", "F", 13, "N", "PURCHASE_DATE_REQUIRED", "구매일 미확인", cond=T, start=T),
        item("흰우유 900ml", "F", 44, "L", "LABEL_DATE_PROVIDED", "유통기한 표시", label="2026-12-18", kind="SELL_BY",
             day="2026-12-18"),
        item("생수 2L x6", "P", 57, "G", "NO_FIXED_PERIOD"),
        R("닭가슴살 1kg", "F", 11, "2026-12-10", "구매 직후 아님, 보관 시작일 직접 입력", start=F_, anchor="2026-12-09"),
        item("연어 300g", "U", 16, "N", "STORAGE_LOCATION_REQUIRED"),
    ]),
    ("D05", "2026-12-05", "2026-12-05", [
        item("훈제연어 150g", "F", None, "I", "INGREDIENT_UNMATCHED", "훈제 가공품은 생연어 규칙 적용 금지"),
        item("새우 500g", "Z", 20, "X", "NO_RULE_FOR_LOCATION", "냉동 규칙 없음", cond=T, start=T),
        R("고등어 2마리", "F", 21, "2026-12-06", "수량 단위 '마리'"),
        R("참치캔 150g*3", "P", 17, "2028-12-05", "2~5년"),
        item("조미김가루 50g", "P", 50, "G", "PRODUCT_LABEL"),
    ]),
    ("D06", "2026-12-10", "2026-12-11", [
        R("애호박 1개", "F", 25, "2026-12-14", "4~5일"),
        item("브로콜리 1개", "F", 27, "X", "CONDITION_NOT_MET", "사용자가 조건 불일치 선택", cond=F_),
        R("파프리카 2입", "F", 30, "2026-12-14", "4~14일"),
        item("깻잎 30g", "F", 32, "G", "CONDITION_SPECIFIC", cond=T, start=T),
        R("대파 1단", "F", 33, "2026-12-17", "1주"),
        item("청양고추 100g", "F", None, "I", "INGREDIENT_UNMATCHED", "59종 밖"),
    ]),
    ("D07", "2026-12-12", "2026-12-12", [
        R("그릭 요거트 450g", "F", 23, "2026-12-19", "1~2주"),
        item("현미밥 210g x3", "P", 1, "X", "NO_RULE_FOR_LOCATION", "즉석밥 실온 규칙 없음", cond=T, start=T),
        R("올리브오일 500ml", "P", 55, "2027-06-12", "6~12개월"),
        R("양송이 200g", "F", 28, "2026-12-15", "3~7일"),
        R("꿀 500g", "P", 54, "2028-12-12", "2년"),
    ]),
    ("D08", "2026-12-14", "2026-12-14", [
        item("*유정란 15구", "F", 13, "L", "LABEL_DATE_PROVIDED", "소비기한 표시 우선", cond=T, start=T,
             label="2026-12-30", kind="USE_BY", day="2026-12-30"),
        R("소고기 우둔살 600g", "F", 19, "2026-12-17", "3~5일"),
        R("돼지 안심 500g", "F", 18, "2026-12-17", "3~5일"),
        item("방울토마토 500g", "F", None, "I", "INGREDIENT_UNMATCHED", "토마토와 다른 품목으로 둠"),
        R("통밀식빵", "P", 9, "2026-12-17", "3~5일"),
    ]),
    ("D09", "2026-12-03", "2026-12-04", [
        item("두유 190ml x16", "P", 43, "G", "PRODUCT_LABEL"),
        R("오트밀 1kg", "P", 7, "2027-12-03", "12개월"),
        R("렌틸콩 500g", "P", 14, "2027-12-03", "1년"),
        R("양배추 1통", "F", 31, "2026-12-10", "1~2주"),
        item("레몬즙 120ml", "F", 45, "X", "CONDITION_NOT_MET", "시판 병제품은 '갓 짠 레몬즙' 냉장 조건 아님", cond=F_),
    ]),
    ("D10", "2026-12-08", "2026-12-09", [
        R("딸기 500g", "F", 42, "2026-12-10", "2~3일"),
        R("가지 3입", "F", 37, "2026-12-12", "4~7일"),
        R("느타리버섯 300g", "F", 36, "2026-12-11", "3~7일"),
        R("양조간장 1.7L", "P", 56, "2029-12-08", "3년"),
        item("소금 1kg", "P", 59, "G", "NO_FIXED_PERIOD"),
        R("파슬리 1팩", "F", 53, "2026-12-10", "2~3일"),
    ]),
]

TEST = [
    ("T01", "2026-12-01", "2026-12-01", [
        R("01 유정란 10구 6,980", "F", 13, "2026-12-22"),
        item("매일우유 900ml", "F", 44, "G", "PRODUCT_LABEL", "브랜드가 붙은 우유"),
        item("국산다진마늘 1kg", "F", 49, "G", "PRODUCT_LABEL", "원산지가 붙어 있음"),
        item("초코우유 200ml", "F", None, "I", "INGREDIENT_UNMATCHED", "가공유"),
        R("부침두부 300g", "F", 12, "2026-12-08"),
    ]),
    ("T02", "2026-02-28", "2026-03-01", [
        R("통감자 2kg", "P", 4, "2026-03-28", "1개월"),
        R("양파 1.5kg", "F", 34, "2026-04-28", "냉장 2개월"),
        R("고구마(국내산) 1kg", "P", 3, "2026-03-14", "2주"),
        R("사과 1.5kg", "F", 39, "2026-03-28", "냉장 4주"),
        item("냉동 블루베리 1kg", "Z", None, "I", "INGREDIENT_UNMATCHED", "냉동 가공품은 생블루베리와 다름"),
    ]),
    ("T03", "2026-12-11", "2026-12-12", [
        R("계란(왕란) 15구", "F", 13, "2027-01-01", "연도 넘김"),
        R("생연어 200g", "F", 16, "2026-12-12"),
        R("대구 1마리", "F", 22, "2026-12-12"),
        item("칵테일새우 300g", "Z", None, "I", "INGREDIENT_UNMATCHED", "자숙 가공 새우"),
        R("돈안심 500g", "F", 18, "2026-12-14"),
    ]),
    ("T04", "2026-12-07", "2026-12-08", [
        item("흰 우유 1L", "F", 44, "L", "LABEL_DATE_PROVIDED", label="2026-12-15", kind="USE_BY", day="2026-12-15"),
        R("참기름 320ml", "P", 47, "2028-12-07"),
        item("들기름 180ml", "F", 48, "G", "OPENING_DATE_REQUIRED"),
        item("간생강 100g", "F", 51, "G", "PRODUCT_LABEL"),
        R("후춧가루 50g", "P", 58, "2028-12-07"),
        item("물티슈 100매", "P", None, "I", "INGREDIENT_UNMATCHED", "식품 아님"),
    ]),
    ("T05", "2026-12-09", "2026-12-09", [
        R("청경채 200g", "F", 35, "2026-12-11"),
        item("시금치 300g", "F", 24, "N", "ANCHOR_DATE_REQUIRED", "보관 시작 시점 미확인", cond=T),
        R("토마토 1kg", "F", 26, "2026-12-16"),
        item("토마토 주스 1L", "F", None, "I", "INGREDIENT_UNMATCHED", "가공 음료"),
        R("바질 20g", "P", 52, "2026-12-14"),
        item("달걀 10구", "P", 13, "X", "NO_RULE_FOR_LOCATION", "실온 규칙 없음", cond=T, start=T),
    ]),
    ("T06", "2026-12-13", "2026-12-14", [
        R("병아리콩 500g", "P", 15, "2027-12-13"),
        R("퀴노아 500g", "P", 5, "2028-12-13"),
        R("메밀국수 400g", "P", 8, "2028-12-13"),
        R("통밀 또띠아 8입", "P", 10, "2027-03-13"),
        R("현미식초 900ml", "P", 46, "2028-12-13"),
        R("잡곡밥 210g", "F", 2, "2026-12-16", "조리한 밥 냉장 조건 확인"),
    ]),
    ("T07", "2026-12-14", "2026-12-14", [
        item("삼다수 2L x6", "P", 57, "G", "NO_FIXED_PERIOD", "생수 브랜드명"),
        item("꽃소금 1kg", "P", 59, "G", "NO_FIXED_PERIOD", "소금 종류 표기"),
        R("그릭요거트 플레인 400g", "F", 23, "2026-12-21", "맛 수식어 붙음"),
        item("김가루 1봉", "P", 50, "G", "PRODUCT_LABEL"),
        item("물 500ml", "P", 57, "G", "NO_FIXED_PERIOD"),
    ]),
    ("T08", "2026-12-02", "2026-12-03", [
        item("닭가슴살 1kg", "F", 11, "L", "LABEL_DATE_PROVIDED", cond=T, start=T, label="2026-12-31", kind="USE_BY",
             day="2026-12-31"),
        item("우유 1L", "F", 44, "V", "LABEL_DATE_INVALID", "표시 기한 형식 오류", label="2026.12.20"),
        R("브로콜리 1송이", "F", 27, "2026-12-05"),
        R("당근 3입", "F", 29, "2026-12-16"),
        R("양송이버섯 250g", "F", 28, "2026-12-05"),
    ]),
    ("T09", "2026-12-10", "2026-12-09", [
        item("유정란 10구", "F", 13, "V", "PURCHASE_DATE_IN_FUTURE", "구매일이 기준일보다 뒤", cond=T, start=T),
        item("우유 1L", "F", 44, "G", "PRODUCT_LABEL", "구매일 오류와 무관한 행"),
    ]),
    ("T10", "2026-12-06", "2026-12-07", [
        R("애호박", "F", 25, "2026-12-10"),
        item("가지", "F", 37, "N", "CONDITION_CONFIRMATION_REQUIRED", start=T),
        R("딸기 1kg", "F", 42, "2026-12-08"),
        R("호두 1kg", "P", 41, "2026-12-20", "실온 2~4주"),
        item("새송이버섯 200g", "F", None, "I", "INGREDIENT_UNMATCHED", "59종 밖"),
        R("느타리 300g", "F", 36, "2026-12-09"),
    ]),
]


def expand(split: str, receipts) -> list[dict]:
    rows = []
    for receipt_id, purchase, as_of, items in receipts:
        for line_no, (raw, loc, cond, start, anchor, label, kind, gid, status, day, reason, note) in enumerate(items, 1):
            data_input = {"storage_location": LOC[loc]}
            if cond is not None:
                data_input["condition_confirmed"] = cond
            if start is not None:
                data_input["storage_started_on_purchase"] = start
            if anchor is not None:
                data_input["anchor_date"] = anchor
            if label is not None:
                data_input["label_date"] = label
                data_input["label_date_kind"] = kind or "UNKNOWN"
            gold_status = STATUS[status]
            rows.append({
                "receipt_id": f"S-{receipt_id}", "split": split, "origin": "synthetic",
                "purchase_date": purchase, "as_of": as_of, "line_no": line_no, "raw_text": raw,
                "input": data_input,
                "gold": {"ingredient_id": gid, "status": gold_status, "date": day, "reason_code": reason,
                         "date_allowed": gold_status in ("RECOMMENDED_DATE", "LABEL_DATE")},
                "reference_version": REFERENCE, "note": note,
            })
    return rows


def main() -> None:
    here = Path(__file__).resolve().parent
    for split, receipts in (("dev", DEV), ("test", TEST)):
        rows = expand(split, receipts)
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        (here / f"{split}.jsonl").write_text(text, encoding="utf-8", newline="\n")
        print(f"{split}: 영수증 {len(receipts)}장, 품목 {len(rows)}건")


if __name__ == "__main__":
    main()
