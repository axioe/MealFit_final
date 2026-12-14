"""OCR 설정 튜닝 실험: 인식 모델은 v5로 두고, 글자 검출(detection) 설정을 개발셋으로 고른다.

바꾸는 값 (PaddleOCR 3.x 검출 후처리):
  limit_side_len     검출 전에 긴 변을 이 크기로 줄이는 한계 (px)
  box_thresh         글자 상자로 인정하는 점수 하한
  unclip_ratio       검출된 글자 영역을 바깥으로 넓히는 배율

선택 기준 (개발셋, photo 이미지): ① 다른 재료로 오식별 0 · 날짜 금지 위반 0, ② 끝단 일치 최대,
③ 같으면 구매일 인식 최대, ④ 같으면 영수증당 시간이 짧은 것. 선택한 설정 하나를 평가셋 clean·photo에서 기본값과 비교한다.

사용: python eval/ocr_tuning.py [--out DIR]
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
os.environ.setdefault("DISABLE_MODEL_SOURCE_CHECK", "True")

from eval.evaluate import load_rows  # noqa: E402
from eval.ocr_eval import evaluate_ocr  # noqa: E402
from mealfit_expiry import load_ruleset  # noqa: E402
from mealfit_expiry.ocr import DET_MODEL, REC_MODEL, PaddleOcrEngine, model_dir  # noqa: E402

SIDE_LENS = (960, 1600, 2400)
BOX_THRESHS = (0.5, 0.6, 0.7)
UNCLIPS = (1.5, 2.0)
DEFAULT = dict(limit_side_len=1600, box_thresh=0.6, unclip_ratio=1.5)  # 배포 설정(limit 1600) + PaddleOCR 기본 후처리값


def make_engine(limit_side_len: int, box_thresh: float, unclip_ratio: float) -> PaddleOcrEngine:
    from paddleocr import PaddleOCR

    engine = PaddleOcrEngine(rec_name=REC_MODEL)
    models = model_dir()
    engine._ocr = PaddleOCR(
        text_detection_model_name=DET_MODEL, text_detection_model_dir=str(models / DET_MODEL),
        text_recognition_model_name=REC_MODEL, text_recognition_model_dir=str(models / REC_MODEL),
        use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False,
        device="cpu", text_det_limit_side_len=limit_side_len, text_det_limit_type="max",
        text_det_box_thresh=box_thresh, text_det_unclip_ratio=unclip_ratio)
    return engine


def compact(stats: dict) -> dict:
    return {k: stats[k] for k in ("receipts", "items", "gold_lines", "paired", "extra_lines", "cer", "date_total", "date_ok",
                                  "text_final", "ocr_final", "ocr_date_violation", "ocr_wrong_date", "ocr_misidentified",
                                  "seconds_per_receipt")}


def run(out: Path) -> dict:
    ruleset = load_ruleset()
    rows = load_rows(sorted((ROOT / "eval" / "data").rglob("*.jsonl")), ruleset)
    dev = [r for r in rows if r.split == "dev"]
    test = [r for r in rows if r.split == "test"]
    result: dict = dict(default=DEFAULT, grid=[], chosen=None, test={})
    for side, box, unclip in itertools.product(SIDE_LENS, BOX_THRESHS, UNCLIPS):
        engine = make_engine(side, box, unclip)
        stats = evaluate_ocr(dev, engine, ("photo",), ruleset)["photo"]
        entry = dict(params=dict(limit_side_len=side, box_thresh=box, unclip_ratio=unclip), dev_photo=compact(stats))
        result["grid"].append(entry)
        print(entry["params"], f"dev photo 일치 {stats['ocr_final']}/{stats['items']} 오식별 {stats['ocr_misidentified']} "
              f"구매일 {stats['date_ok']}/{stats['date_total']} {stats['seconds_per_receipt']:.1f}s", flush=True)

    def key(entry):
        d = entry["dev_photo"]
        return (d["ocr_misidentified"] + d["ocr_date_violation"], -d["ocr_final"], -d["date_ok"], d["seconds_per_receipt"])

    chosen = min(result["grid"], key=key)
    result["chosen"] = chosen["params"]
    for label, params in (("default", DEFAULT), ("chosen", chosen["params"])):
        engine = make_engine(**params)
        stats = evaluate_ocr(test, engine, ("clean", "photo"), ruleset)
        result["test"][label] = dict(params=params, **{v: compact(s) for v, s in stats.items()})
        print(label, params, {v: f"{s['ocr_final']}/{s['items']} 오식별 {s['ocr_misidentified']}" for v, s in stats.items()}, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ocr_tuning.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "eval" / "reports")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    run(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
