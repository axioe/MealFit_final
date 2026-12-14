"""OCR 단계 평가: 영수증 이미지 → 품목 줄 → 기존 판정 엔진.

    python eval/ocr_eval.py                 # test 분할, clean·photo 두 종류
    python eval/ocr_eval.py --split dev --variants photo
    python eval/ocr_eval.py --rec-model korean_PP-OCRv5_mobile_rec --name 2026-12-14-ocr-test-v5

평가 데이터의 영수증을 이미지로 그린 뒤(eval/ocr_receipts.py) OCR로 읽어 다음을 잰다.
  - 품목 줄 검출: 정답 품목 줄 중 OCR 품목 줄과 짝지어진 비율, 품목이 아닌데 품목으로 나온 줄
  - 글자 정확도: 짝지은 줄의 상품명을 정규화(수량·단위·원산지 제거)한 뒤의 문자 오류율(CER, 공백 제외),
    정규화한 품목명이 정답과 완전히 같은 비율
  - 구매일 인식
  - 끝단 결과: OCR 줄을 원문 대신 넣고 같은 사용자 입력으로 판정했을 때의 최종 결과 일치율.
    텍스트 입력 결과와 나란히 보여 OCR 때문에 생긴 차이만 본다.
합성 이미지는 실제 촬영보다 쉬우므로 실제 영수증 사진 성능은 따로 재야 한다.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from mealfit_expiry import load_ruleset, predict_receipt  # noqa: E402
from mealfit_expiry.engine import without_overrides  # noqa: E402
from mealfit_expiry.models import ItemInput, ReceiptInput  # noqa: E402
from mealfit_expiry.normalize import normalize_text  # noqa: E402
from mealfit_expiry.ocr import ROW_INDEX, OcrEngine, load_image, read_receipt  # noqa: E402

from eval.evaluate import group_receipts, judge, load_rows, wilson  # noqa: E402
from eval.ocr_receipts import VARIANTS, receipt_lines, render  # noqa: E402
from eval.systems import Prediction  # noqa: E402

PAIR_THRESHOLD = 0.5


NUMBER_COLUMNS = re.compile(r"(?:\s+[\d,]+)+\s*원?\s*$")


def name_part(text: str) -> str:
    """품목 행에서 상품명 부분만: 앞 순번과 뒤 숫자 열(단가·수량·금액)을 뺀다. 정답·OCR 양쪽에 같게 적용."""
    return NUMBER_COLUMNS.sub("", ROW_INDEX.sub("", text)).strip()


def _plain(text: str) -> str:
    """식별이 보는 형태(정규화 후 공백 제거)로 비교한다. 수량·단위 표기 차이는 세지 않는다."""
    return "".join(normalize_text(name_part(text)).split())


def cer(reference: str, hypothesis: str) -> float:
    """공백을 뺀 문자 오류율(편집 거리 / 정답 길이)."""
    ref, hyp = _plain(reference), _plain(hypothesis)
    previous = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        current = [i]
        for j, hc in enumerate(hyp, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (rc != hc)))
        previous = current
    return previous[-1] / max(1, len(ref))


def pair_lines(gold: list[str], ocr: list[str]) -> list[int | None]:
    """정답 줄마다 가장 비슷한 OCR 줄(순서 유지, 한 번만 사용)."""
    pairs: list[int | None] = []
    used: set[int] = set()
    for text in gold:
        best, best_score = None, PAIR_THRESHOLD
        for j, candidate in enumerate(ocr):
            if j in used:
                continue
            score = difflib.SequenceMatcher(None, _plain(text), _plain(candidate)).ratio()
            if score > best_score:
                best, best_score = j, score
        if best is not None:
            used.add(best)
        pairs.append(best)
    return pairs


def _predict(receipt: ReceiptInput, ruleset) -> list[Prediction]:
    results = predict_receipt(without_overrides(receipt), ruleset=ruleset)
    return [Prediction(r.auto_ingredient.id if r.auto_ingredient else None, r.status.value, r.date, r.reason_code)
            for r in results]


def evaluate_ocr(rows, engine: OcrEngine, variants, ruleset, seed: int = 42) -> dict:
    out: dict = {}
    for variant in variants:
        stats = dict(receipts=0, gold_lines=0, paired=0, extra_lines=0, cer_sum=0.0, name_exact=0,
                     date_total=0, date_ok=0, items=0, text_final=0, ocr_final=0, ocr_date_violation=0, ocr_wrong_date=0,
                     ocr_misidentified=0,
                     seconds=0.0, failures=[])
        for items, receipt in group_receipts(rows):
            stats["receipts"] += 1
            receipt_id = items[0].receipt_id
            image_bytes = render(receipt_lines(receipt_id, receipt.purchase_date, [r.raw_text for r in items], seed),
                                 variant, seed, receipt_id)
            started = time.perf_counter()
            result = read_receipt(load_image(image_bytes), engine)
            stats["seconds"] += time.perf_counter() - started
            ocr_lines = [line.text for line in result.items]
            pairs = pair_lines([r.raw_text for r in items], ocr_lines)
            stats["gold_lines"] += len(items)
            stats["extra_lines"] += len(ocr_lines) - len({p for p in pairs if p is not None})
            if receipt.purchase_date:
                stats["date_total"] += 1
                stats["date_ok"] += result.purchase_date == receipt.purchase_date

            # 끝단: OCR 줄로 원문을 바꾸고 나머지 입력은 그대로. 짝이 없으면 빈 줄(품목 누락).
            ocr_items = []
            for row, item, pair in zip(items, receipt.items, pairs):
                text = ocr_lines[pair] if pair is not None else ""
                if pair is not None:
                    stats["paired"] += 1
                    stats["cer_sum"] += cer(row.raw_text, text)
                    stats["name_exact"] += normalize_text(text) == normalize_text(row.raw_text)
                ocr_items.append(ItemInput.from_dict({**row.input, "raw_text": text or "(인식 실패)"}))
            ocr_receipt = ReceiptInput(items=tuple(ocr_items), purchase_date=receipt.purchase_date, as_of=receipt.as_of)
            for row, text_pred, ocr_pred, pair in zip(items, _predict(receipt, ruleset), _predict(ocr_receipt, ruleset),
                                                      pairs):
                stats["items"] += 1
                text_ok = judge(row, text_pred)["final_ok"]
                ocr_verdict = judge(row, ocr_pred)
                stats["text_final"] += text_ok
                # OCR이 품목 줄을 놓치면 정답이 '재료 확인 필요'여도 맞은 것으로 치지 않는다.
                ocr_verdict["final_ok"] = ocr_verdict["final_ok"] and pair is not None
                stats["ocr_final"] += ocr_verdict["final_ok"]
                stats["ocr_date_violation"] += ocr_verdict["date_violation"]
                stats["ocr_wrong_date"] += ocr_verdict["wrong_date"]
                # 가장 위험한 오류: OCR 오독이 정답과 다른 재료에 자동 연결됨
                stats["ocr_misidentified"] += (ocr_pred.ingredient_id is not None
                                               and ocr_pred.ingredient_id != row.gold["ingredient_id"])
                if text_ok and not ocr_verdict["final_ok"]:
                    stats["failures"].append(dict(receipt_id=receipt_id, line_no=row.line_no, gold_text=row.raw_text,
                                                  ocr_text=ocr_lines[pair] if pair is not None else None,
                                                  ocr_status=ocr_pred.status))
        stats["cer"] = stats.pop("cer_sum") / max(1, stats["paired"])
        stats["paired_ci95"] = wilson(stats["paired"], stats["gold_lines"])
        stats["ocr_final_ci95"] = wilson(stats["ocr_final"], stats["items"])
        stats["seconds_per_receipt"] = stats.pop("seconds") / max(1, stats["receipts"])
        out[variant] = stats
    return out


def _pct(hits: int, total: int) -> str:
    return f"{hits / total:.1%} ({hits}/{total})" if total else "-"


def render_markdown(report: dict, meta: dict) -> str:
    lines = [f"# OCR 단계 평가 — {meta['date']}", "",
             "| 항목 | 값 |", "|---|---|",
             f"| 커밋 | `{meta['commit']}`{' (작업 트리 변경 있음)' if meta['dirty'] else ''} |",
             f"| OCR 엔진 | `{meta['engine']}` |",
             f"| 데이터 | {meta['split']} 분할 합성 영수증 {meta['receipts']}장을 이미지로 그림 (seed {meta['seed']}) |",
             f"| 기준표 / 별칭 | `{meta['reference_version']}` / `{meta['alias_version']}` |", "",
             "> 합성 이미지는 글꼴·배치가 깨끗해 실제 촬영보다 쉽다. **실제 영수증 사진 성능은 미측정**이다.", "",
             "## 결과", "",
             "| 이미지 | 품목 줄 검출 | 품목 아닌 줄 혼입 | 문자 오류율 | 품목명 완전 일치 | 구매일 인식 | 최종 결과 일치 (텍스트 입력 → OCR) | 다른 재료로 오식별 | 날짜 금지 위반 | 잘못된 날짜 | 영수증당 시간 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for variant, s in report.items():
        lines.append(
            f"| {variant} | {_pct(s['paired'], s['gold_lines'])} | {s['extra_lines']} | {s['cer']:.1%} | "
            f"{_pct(s['name_exact'], s['paired'])} | {_pct(s['date_ok'], s['date_total'])} | "
            f"{_pct(s['text_final'], s['items'])} → {_pct(s['ocr_final'], s['items'])} | {s['ocr_misidentified']} | "
            f"{s['ocr_date_violation']} | {s['ocr_wrong_date']} | "
            f"{s['seconds_per_receipt']:.1f}초 |")
    lines += ["", "- 품목 줄 검출: 정답 품목 줄과 OCR 품목 줄을 정규화한 상품명의 문자열 유사도(0.5 초과)로 짝지은 비율",
              "- 문자 오류율: 정규화한 상품명 기준(공백 제외). 수량·단위를 잘못 읽은 것은 식별에 영향이 없으면 세지 않음",
              "- 품목명 완전 일치: 짝지은 줄을 정규화했을 때 정답 원문의 정규화 결과와 같은 비율(식별에 영향을 주는 오류만 셈)",
              "- 최종 결과 일치: 같은 사용자 입력(보관 장소·조건 등)에 원문만 OCR 결과로 바꿔 판정. 사용자 수정은 없음", "",
              "## OCR 때문에 틀린 품목 (텍스트 입력은 맞음)", ""]
    for variant, s in report.items():
        lines.append(f"### {variant}")
        lines.append("")
        if not s["failures"]:
            lines += ["없음", ""]
            continue
        lines += ["| 영수증 | 줄 | 정답 원문 | OCR 결과 | OCR 판정 |", "|---|---|---|---|---|"]
        for f in s["failures"]:
            lines.append(f"| {f['receipt_id']} | {f['line_no']} | {f['gold_text']} | {f['ocr_text'] or '(짝 없음)'} | "
                         f"{f['ocr_status']} |")
        lines.append("")
    return "\n".join(lines)


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def main(argv: list[str] | None = None, engine: OcrEngine | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "eval" / "data")
    parser.add_argument("--split", default="test", choices=("dev", "test"))
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=ROOT / "eval" / "reports")
    parser.add_argument("--name")
    parser.add_argument("--rec-model", help="한국어 인식 모델 (기본 korean_PP-OCRv3_mobile_rec)")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    ruleset = load_ruleset()
    rows = [r for r in load_rows(sorted(args.data.rglob("*.jsonl")), ruleset) if r.split == args.split]
    if engine is None:
        from mealfit_expiry.ocr import PaddleOcrEngine
        engine = PaddleOcrEngine(rec_name=args.rec_model)
    report = evaluate_ocr(rows, engine, args.variants, ruleset, args.seed)
    meta = dict(date=date.today().isoformat(), commit=_git("rev-parse", "--short", "HEAD"),
                dirty=bool(_git("status", "--porcelain", "--", "src", "eval/data", "eval/ocr_eval.py",
                                "eval/ocr_receipts.py", "eval/evaluate.py")), engine=engine.name,
                split=args.split, receipts=len({r.receipt_id for r in rows}), seed=args.seed,
                reference_version=ruleset.reference_version, alias_version=ruleset.alias_version)
    name = args.name or f"{meta['date']}-ocr-{args.split}"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{name}.json").write_text(json.dumps(dict(meta=meta, variants=report), ensure_ascii=False, indent=2),
                                          encoding="utf-8", newline="\n")
    (args.out / f"{name}.md").write_text(render_markdown(report, meta) + "\n", encoding="utf-8", newline="\n")
    for variant, s in report.items():
        print(f"{variant:6} 줄 검출 {_pct(s['paired'], s['gold_lines'])} CER {s['cer']:.1%} "
              f"최종 일치 {_pct(s['text_final'], s['items'])} → {_pct(s['ocr_final'], s['items'])} "
              f"오식별 {s['ocr_misidentified']} 금지위반 {s['ocr_date_violation']} 잘못된날짜 {s['ocr_wrong_date']}")
    print(f"리포트: {args.out / (name + '.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
