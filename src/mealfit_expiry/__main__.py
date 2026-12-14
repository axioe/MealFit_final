"""명령줄 실행.

    python -m mealfit_expiry predict --input receipt.json [--output out.json]
    python -m mealfit_expiry predict --text "유정란 10구" --purchase-date 2026-12-01
    python -m mealfit_expiry coverage
    python -m mealfit_expiry acceptance      # PRD 인수 사례 7건 재현
    python -m mealfit_expiry ocr-setup       # OCR 모델 받기 (최초 1회, pip install -e ".[ocr]" 필요)
    python -m mealfit_expiry ocr receipt.jpg # 영수증 사진 → 품목 줄
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mealfit_expiry.engine import load_ruleset, predict_receipt
from mealfit_expiry.models import ReceiptInput


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mealfit_expiry")
    sub = parser.add_subparsers(dest="command", required=True)

    predict = sub.add_parser("predict", help="영수증 입력 JSON 또는 텍스트를 판정한다")
    source = predict.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="ReceiptInput 형식 JSON 파일")
    source.add_argument("--text", help="품목 원문(여러 줄은 \\n으로 구분). 조건은 모두 미입력으로 처리")
    predict.add_argument("--purchase-date")
    predict.add_argument("--as-of")
    predict.add_argument("--output", type=Path)
    predict.add_argument("--rules", type=Path, help="다른 기준표 JSON (--rules-sha256 필수)")
    predict.add_argument("--rules-sha256")
    predict.add_argument("--aliases", type=Path)

    sub.add_parser("coverage", help="59종 처리 현황")
    sub.add_parser("acceptance", help="PRD 인수 사례 7건 재현 (실패 시 종료 코드 1)")
    setup = sub.add_parser("ocr-setup", help="OCR 검출·인식 모델을 받아 둔다 (최초 1회)")
    setup.add_argument("--rec-model", help="한국어 인식 모델 (기본 korean_PP-OCRv3_mobile_rec)")
    ocr = sub.add_parser("ocr", help="영수증 사진에서 품목 줄과 구매일 후보를 읽는다")
    ocr.add_argument("image", type=Path)
    ocr.add_argument("--rec-model", help="한국어 인식 모델 (기본: 환경 변수 MEALFIT_OCR_REC_MODEL 또는 v3)")

    args = parser.parse_args(argv)
    if args.command == "coverage":
        return _coverage()
    if args.command == "acceptance":
        return _acceptance()
    if args.command == "ocr-setup":
        from mealfit_expiry.ocr import setup_models

        print(f"OCR 모델: {setup_models(rec_name=args.rec_model)}")
        return 0
    if args.command == "ocr":
        return _ocr(args.image, args.rec_model)

    ruleset = load_ruleset(args.rules, args.aliases, expected_sha256=args.rules_sha256)
    if args.input:
        data = json.loads(args.input.read_text(encoding="utf-8-sig"))
        receipt = ReceiptInput.from_dict(data)
    else:
        receipt = ReceiptInput.from_text(args.text.replace("\\n", "\n"), args.purchase_date, args.as_of)
    results = [r.to_dict() for r in predict_receipt(receipt, ruleset=ruleset)]
    payload = json.dumps(
        {"reference_version": ruleset.reference_version, "alias_version": ruleset.alias_version, "results": results},
        ensure_ascii=False, indent=2,
    )
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(payload)
    return 0


def _coverage() -> int:
    ruleset = load_ruleset()
    sys.stdout.reconfigure(encoding="utf-8")
    table = ruleset.table
    date_count = sum(1 for i in table.ingredients.values() if i.rules)
    print(f"{table.reference_version} / {ruleset.alias_version}")
    print(f"표준 {len(table.ingredients)}종 = 조건부 날짜 {date_count}종 + 안내 {len(table.ingredients) - date_count}종")
    for ingredient in table.ingredients.values():
        if ingredient.rules:
            detail = ", ".join(
                f"{r.storage_location} {r.duration_min}~{r.duration_max} {r.duration_unit} ({r.state_label})"
                for r in ingredient.rules
            )
        else:
            detail = f"안내: {ingredient.guidance.type}"
        print(f"{ingredient.ingredient_id:>2} {ingredient.name}: {detail}")
    return 0


def _acceptance() -> int:
    from mealfit_expiry.acceptance import run_acceptance

    ruleset = load_ruleset()
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"PRD 인수 사례 — {ruleset.reference_version} / {ruleset.alias_version}")
    results = run_acceptance(ruleset)
    for r in results:
        print(f"[{'통과' if r.passed else '실패'}] {r.case.case_id} {r.case.title}")
        print(f"       기대: {r.case.expected}")
        print(f"       결과: {r.actual}")
        for failed in r.failed_checks:
            print(f"       ✗ {failed}")
    passed = sum(r.passed for r in results)
    print(f"{passed}/{len(results)} 통과")
    return 0 if passed == len(results) else 1


def _ocr(path: Path, rec_name: str | None = None) -> int:
    from mealfit_expiry.ocr import PaddleOcrEngine, load_image, read_receipt

    sys.stdout.reconfigure(encoding="utf-8")
    result = read_receipt(load_image(path.read_bytes()), PaddleOcrEngine(rec_name=rec_name))
    print(f"# 구매일 후보: {result.purchase_date or '없음'} · 행 {result.rows}개 중 품목 {len(result.items)}개")
    for line in result.items:
        print(f"{line.text}{'    # 신뢰도 낮음 %.2f' % line.confidence if line.low_confidence else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
