"""실제 영수증 사진 OCR 평가: 사진 폴더 + 정답 CSV → 끝단 성능 리포트.

    python eval/ocr_photo_eval.py --photos 사진폴더 --answers 정답.csv
    python eval/ocr_photo_eval.py --photos 사진폴더 --answers 정답.csv --rec-model korean_PP-OCRv3_mobile_rec

입력
  --photos   영수증 사진 폴더(JPEG·PNG, 하위 폴더 허용). 파일 이름(확장자 뺀 것)이 정답 CSV의 영수증ID와 같아야 한다.
             하위 폴더 이름은 촬영 조건 묶음으로 쓴다(예: 밝음/, 구겨짐/, 어두움/) → 폴더별 결과표가 따로 생긴다.
  --answers  정답 CSV. 형식은 eval/templates/real_receipts_template.csv와 같다(UTF-8). 변환·검사는 import_csv와 같다.
             정답은 사진을 보고 사람이 쓴다. 모델 결과를 베끼지 않는다.

채점은 합성 이미지 평가(eval/ocr_eval.py)와 같은 함수를 쓴다.
  사진 → OCR → 품목 줄·구매일 → 같은 사용자 입력(보관 장소·조건 등)으로 판정 → 정답과 비교
  · 텍스트 입력(정답 원문을 그대로 넣었을 때)과 나란히 놓아 OCR 때문에 생긴 차이만 본다.
  · 가장 위험한 오류인 '다른 재료로 오식별'과 '날짜 금지 위반'을 따로 센다.
  · 읽지 못한 사진(형식·용량 오류)은 품목을 하나도 못 읽은 것으로 채점하고 따로 알린다.
표본이 작으면 1건이 몇 %p를 움직이므로 95% 신뢰구간을 함께 적는다.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from mealfit_expiry import load_ruleset  # noqa: E402
from mealfit_expiry.ocr import (OcrEngine, ReceiptImageError, extract_items, load_image,  # noqa: E402
                                read_receipt)

from eval.evaluate import group_receipts, load_rows  # noqa: E402
from eval.import_csv import ImportError_, convert  # noqa: E402
from eval.ocr_eval import finish_stats, new_stats, score_receipt  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
NUMERIC = ("receipts", "gold_lines", "paired", "extra_lines", "cer_sum", "name_exact", "date_total", "date_ok", "items",
           "text_final", "ocr_final", "ocr_date_violation", "ocr_wrong_date", "ocr_misidentified", "seconds")


class PhotoEvalError(ValueError):
    pass


def load_answers(csv_path: Path, ruleset):
    """정답 CSV → 검사를 통과한 평가 행. 실패하면 PhotoEvalError(행 번호가 들어 있음)."""
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        cells = list(csv.DictReader(handle))
    try:
        converted = convert(cells, ruleset)
    except ImportError_ as error:
        raise PhotoEvalError(f"정답 CSV 변환 실패: {error}") from error
    with tempfile.TemporaryDirectory() as tmp:
        probe = Path(tmp) / "answers.jsonl"
        probe.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in converted), encoding="utf-8")
        try:
            return load_rows([probe], ruleset)
        except ValueError as error:
            raise PhotoEvalError(f"정답 검사 실패: {error}") from error


def find_photos(folder: Path) -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            found[path.stem.lower()].append(path)
    return found


def match_photos(receipt_ids: list[str], folder: Path) -> tuple[dict[str, Path], list[str], list[Path]]:
    """영수증ID → 사진. (찾은 것, 사진이 없는 영수증ID, 정답이 없는 사진)."""
    found = find_photos(folder)
    matched: dict[str, Path] = {}
    missing = []
    for receipt_id in receipt_ids:
        paths = found.get(receipt_id.lower(), [])
        if len(paths) > 1:
            raise PhotoEvalError(f"영수증ID {receipt_id}에 해당하는 사진이 {len(paths)}장입니다: "
                                 + ", ".join(str(p.relative_to(folder)) for p in paths))
        if paths:
            matched[receipt_id] = paths[0]
        else:
            missing.append(receipt_id)
    known = {i.lower() for i in receipt_ids}
    extra = [p for stem, paths in found.items() if stem not in known for p in paths]
    return matched, missing, extra


def merge(total: dict, part: dict) -> None:
    for key in NUMERIC:
        total[key] += part[key]
    total["failures"].extend(part["failures"])


def evaluate_photos(rows, photos: dict[str, Path], folder: Path, engine: OcrEngine, ruleset) -> dict:
    """사진마다 읽고 채점한다. 반환: 전체·폴더별 합계, 영수증별 결과, 읽지 못한 사진."""
    total = new_stats()
    groups: dict[str, dict] = defaultdict(new_stats)
    per_receipt, unreadable = [], []
    for items, receipt in group_receipts([r for r in rows if r.receipt_id in photos]):
        receipt_id = items[0].receipt_id
        path = photos[receipt_id]
        started = time.perf_counter()
        try:
            result = read_receipt(load_image(path.read_bytes()), engine)
            note = ""
        except ReceiptImageError as error:
            result, note = extract_items([], engine.name), str(error)
            unreadable.append(dict(receipt_id=receipt_id, file=str(path.relative_to(folder)), reason=note))
        seconds = time.perf_counter() - started
        one = new_stats()
        one["seconds"] = seconds
        score_receipt(one, items, receipt, result, ruleset)
        group = path.parent.relative_to(folder).as_posix()
        merge(total, one)
        merge(groups[group if group != "." else "(폴더 없음)"], one)
        per_receipt.append(dict(receipt_id=receipt_id, file=path.relative_to(folder).as_posix(), items=one["items"],
                                paired=one["paired"], ocr_final=one["ocr_final"], text_final=one["text_final"],
                                date_read=result.purchase_date, date_gold=receipt.purchase_date,
                                misidentified=one["ocr_misidentified"], date_violation=one["ocr_date_violation"],
                                seconds=seconds, note=note))
    return dict(total=finish_stats(total), groups={g: finish_stats(s) for g, s in sorted(groups.items())},
                receipts=per_receipt, unreadable=unreadable)


def _pct(hits: int, total: int) -> str:
    return f"{hits / total:.1%} ({hits}/{total})" if total else "-"


def _ci(interval) -> str:
    return "-" if interval is None else f"{interval[0]:.0%}~{interval[1]:.0%}"


def _row(name: str, s: dict) -> str:
    return (f"| {name} | {s['receipts']} | {s['items']} | {_pct(s['paired'], s['gold_lines'])} | {s['extra_lines']} | "
            f"{s['cer']:.1%} | {_pct(s['date_ok'], s['date_total'])} | {_pct(s['text_final'], s['items'])} | "
            f"{_pct(s['ocr_final'], s['items'])} | {_ci(s['ocr_final_ci95'])} | {s['ocr_misidentified']} | "
            f"{s['ocr_date_violation']} | {s['ocr_wrong_date']} | {s['seconds_per_receipt']:.1f}초 |")


TABLE_HEAD = ("| 구분 | 영수증 | 품목 | 품목 줄 검출 | 품목 아닌 줄 혼입 | 문자 오류율 | 구매일 인식 | "
              "최종 일치(텍스트 입력) | 최종 일치(OCR) | OCR 95% 구간 | 다른 재료로 오식별 | 날짜 금지 위반 | "
              "잘못된 날짜 | 영수증당 시간 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")


def render_markdown(report: dict, meta: dict) -> str:
    total = report["total"]
    lines = [f"# 실제 영수증 사진 OCR 평가 — {meta['date']}", "",
             "| 항목 | 값 |", "|---|---|",
             f"| 커밋 | `{meta['commit']}`{' (작업 트리 변경 있음)' if meta['dirty'] else ''} |",
             f"| OCR 엔진 | `{meta['engine']}` |",
             f"| 사진 / 정답 | 사진 {meta['photos']}장 평가 (정답 CSV `{meta['answers']}`) |",
             f"| 기준표 / 별칭 | `{meta['reference_version']}` / `{meta['alias_version']}` |", ""]
    if meta["missing"]:
        lines += [f"> 사진이 없어 평가에서 뺀 영수증ID {len(meta['missing'])}개: " + ", ".join(meta["missing"]), ""]
    if meta["extra"]:
        lines += [f"> 정답이 없어 쓰지 않은 사진 {len(meta['extra'])}장: " + ", ".join(meta["extra"]), ""]
    if total["receipts"] < 30 or total["items"] < 100:
        lines += [f"> 표본이 작다(영수증 {total['receipts']}장, 품목 {total['items']}건). 1건이 약 "
                  f"{100 / max(1, total['items']):.1f}%p를 움직이므로 95% 구간을 함께 보고, 순위를 단정하지 않는다.", ""]
    lines += ["## 전체 결과", "", TABLE_HEAD, _row("실제 사진", total), ""]
    if len(report["groups"]) > 1:
        lines += ["## 폴더(촬영 조건)별 결과", "", TABLE_HEAD]
        lines += [_row(name, s) for name, s in report["groups"].items()]
        lines.append("")
    lines += ["- 최종 일치(텍스트 입력): 정답 원문을 그대로 입력했을 때의 결과. OCR 때문에 생긴 차이는 두 열의 차이다.",
              "- 최종 일치(OCR): 같은 사용자 입력에 원문만 OCR 결과로 바꿔 판정. 품목 줄을 놓치면 틀린 것으로 센다.",
              "- 다른 재료로 오식별·날짜 금지 위반은 0이어야 한다. 0이 아니면 아래 표에서 원인 줄을 먼저 본다.", ""]
    if report["unreadable"]:
        lines += ["## 읽지 못한 사진", "", "| 영수증 | 파일 | 사유 |", "|---|---|---|"]
        lines += [f"| {u['receipt_id']} | {u['file']} | {u['reason']} |" for u in report["unreadable"]]
        lines.append("")
    lines += ["## 영수증별 결과", "", "| 영수증 | 파일 | 품목 | 줄 검출 | 최종 일치(OCR) | 구매일 읽음 / 정답 | 오식별 | 날짜 금지 위반 | 시간 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in report["receipts"]:
        lines.append(f"| {r['receipt_id']} | {r['file']} | {r['items']} | {r['paired']}/{r['items']} | "
                     f"{r['ocr_final']}/{r['items']} | {r['date_read'] or '-'} / {r['date_gold'] or '-'} | "
                     f"{r['misidentified']} | {r['date_violation']} | {r['seconds']:.1f}초 |")
    lines += ["", "## OCR 때문에 틀린 품목 (텍스트 입력은 맞음)", ""]
    if not total["failures"]:
        lines.append("없음")
    else:
        lines += ["| 영수증 | 줄 | 정답 원문 | OCR 결과 | OCR 판정 |", "|---|---|---|---|---|"]
        lines += [f"| {f['receipt_id']} | {f['line_no']} | {f['gold_text']} | {f['ocr_text'] or '(짝 없음)'} | {f['ocr_status']} |"
                  for f in total["failures"]]
    return "\n".join(lines)


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def main(argv: list[str] | None = None, engine: OcrEngine | None = None) -> int:
    from mealfit_expiry.ocr import REC_MODELS

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--photos", type=Path, required=True, help="영수증 사진 폴더(파일 이름 = 영수증ID)")
    parser.add_argument("--answers", type=Path, required=True, help="정답 CSV (real_receipts_template.csv 형식)")
    parser.add_argument("--out", type=Path, default=ROOT / "eval" / "reports")
    parser.add_argument("--name", help="리포트 파일 이름 앞부분 (기본: 날짜-ocr-photo)")
    parser.add_argument("--rec-model", choices=REC_MODELS, help="한국어 인식 모델 (기본: 배포 기본 모델)")
    parser.add_argument("--skip-missing", action="store_true", help="사진이 없는 영수증ID는 빼고 평가")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    if not args.photos.is_dir() or not args.answers.is_file():
        print("사진 폴더나 정답 CSV를 찾을 수 없습니다.", file=sys.stderr)
        return 2
    ruleset = load_ruleset()
    try:
        rows = load_answers(args.answers, ruleset)
        receipt_ids = sorted({r.receipt_id for r in rows})
        photos, missing, extra = match_photos(receipt_ids, args.photos)
    except PhotoEvalError as error:
        print(error, file=sys.stderr)
        return 1
    if missing and not args.skip_missing:
        print(f"사진이 없는 영수증ID {len(missing)}개: {', '.join(missing)}\n"
              "사진을 추가하거나 --skip-missing으로 빼고 평가하세요.", file=sys.stderr)
        return 1
    if not photos:
        print("평가할 사진이 없습니다. 파일 이름이 영수증ID와 같은지 확인하세요.", file=sys.stderr)
        return 1
    if engine is None:
        from mealfit_expiry.ocr import PaddleOcrEngine

        engine = PaddleOcrEngine(rec_name=args.rec_model)

    report = evaluate_photos(rows, photos, args.photos, engine, ruleset)
    meta = dict(date=date.today().isoformat(), commit=_git("rev-parse", "--short", "HEAD"),
                dirty=bool(_git("status", "--porcelain", "--", "src", "eval/ocr_photo_eval.py", "eval/ocr_eval.py")),
                engine=engine.name, photos=len(photos), answers=args.answers.name, missing=missing,
                extra=[p.name for p in extra], reference_version=ruleset.reference_version,
                alias_version=ruleset.alias_version)
    name = args.name or f"{meta['date']}-ocr-photo"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{name}.json").write_text(json.dumps(dict(meta=meta, **report), ensure_ascii=False, indent=2),
                                           encoding="utf-8", newline="\n")
    (args.out / f"{name}.md").write_text(render_markdown(report, meta) + "\n", encoding="utf-8", newline="\n")
    s = report["total"]
    print(f"{engine.name}\n사진 {s['receipts']}장 · 품목 {s['items']}건")
    print(f"  품목 줄 검출 {_pct(s['paired'], s['gold_lines'])}  구매일 {_pct(s['date_ok'], s['date_total'])}")
    print(f"  최종 일치 {_pct(s['text_final'], s['items'])} → {_pct(s['ocr_final'], s['items'])}  (95% 구간 {_ci(s['ocr_final_ci95'])})")
    print(f"  오식별 {s['ocr_misidentified']} · 날짜 금지 위반 {s['ocr_date_violation']} · 잘못된 날짜 {s['ocr_wrong_date']}")
    if report["unreadable"]:
        print(f"  읽지 못한 사진 {len(report['unreadable'])}장: " + ", ".join(u["file"] for u in report["unreadable"]))
    print(f"리포트: {args.out / (name + '.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
