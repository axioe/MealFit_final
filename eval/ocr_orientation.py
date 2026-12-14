"""OCR 회전 보정 실험: 영수증 사진이 90°·180°·270° 돌아 들어왔을 때 읽기 방식을 비교한다.

비교 방식
  none      보정 없음 (현재 배포 설정)
  classify  PaddleOCR 문서 방향 분류기(use_doc_orientation_classify)로 먼저 바로잡기
  search_sum   0·90·180·270°를 모두 읽어 인식 신뢰도 '합'이 가장 큰 방향을 고르기 (추가 모델 없음, 읽기 4배)
  search_mean  같은 방식이되 신뢰도 '평균'이 가장 큰 방향을 고르기 (합은 조각 수가 많은 틀린 방향에 유리해 보완)

같은 합성 영수증(clean)을 3개 각도로 돌려 만들고, 개발셋으로 방식을 고른 뒤 평가셋으로 확인한다.
선택 기준: ① 오식별·날짜 금지 위반 0 → ② 끝단 일치 최대 → ③ 같으면 영수증당 시간이 짧은 것.

사용: python eval/ocr_orientation.py [--out DIR]
"""
from __future__ import annotations

import argparse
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

ANGLES = (90, 180, 270)
STRATEGIES = ("none", "classify", "search_sum", "search_mean")


def paddle_engine(classify: bool) -> PaddleOcrEngine:
    from paddleocr import PaddleOCR

    engine = PaddleOcrEngine(rec_name=REC_MODEL)
    models = model_dir()
    engine._ocr = PaddleOCR(
        text_detection_model_name=DET_MODEL, text_detection_model_dir=str(models / DET_MODEL),
        text_recognition_model_name=REC_MODEL, text_recognition_model_dir=str(models / REC_MODEL),
        use_doc_orientation_classify=classify, use_doc_unwarping=False, use_textline_orientation=False,
        device="cpu", text_det_limit_side_len=1600, text_det_limit_type="max")
    return engine


class RotatedEngine:
    """입력 이미지를 angle만큼 돌린 뒤 strategy대로 읽는 래퍼. evaluate_ocr가 그대로 쓴다."""

    def __init__(self, base: PaddleOcrEngine, strategy: str, angle: int):
        self.base, self.strategy, self.angle = base, strategy, angle
        self.name = f"{base.name}|{strategy}|{angle}"

    def read(self, image):
        image = image.rotate(self.angle, expand=True)
        if not self.strategy.startswith("search"):
            return self.base.read(image)
        best, best_score = [], -1.0
        for turn in (0, 90, 180, 270):
            fragments = self.base.read(image.rotate(turn, expand=True))
            total = sum(f.confidence for f in fragments)
            score = total if self.strategy == "search_sum" else total / max(1, len(fragments))
            if score > best_score:
                best, best_score = fragments, score
        return best


def run_strategy(strategy: str, rows, ruleset) -> dict:
    base = paddle_engine(classify=(strategy == "classify"))
    total = dict(items=0, ocr_final=0, ocr_misidentified=0, ocr_date_violation=0, date_ok=0, date_total=0, receipts=0, seconds=0.0,
                 by_angle={})
    for angle in ANGLES:
        stats = evaluate_ocr(rows, RotatedEngine(base, strategy, angle), ("clean",), ruleset)["clean"]
        for key in ("items", "ocr_final", "ocr_misidentified", "ocr_date_violation", "date_ok", "date_total", "receipts"):
            total[key] += stats[key]
        total["seconds"] += stats["seconds_per_receipt"] * stats["receipts"]
        total["by_angle"][angle] = f"{stats['ocr_final']}/{stats['items']}"
    total["seconds_per_receipt"] = total.pop("seconds") / max(1, total["receipts"])
    return total


def run(out: Path, strategies: tuple[str, ...] = STRATEGIES, name: str = "ocr_orientation") -> dict:
    ruleset = load_ruleset()
    rows = load_rows(sorted((ROOT / "eval" / "data").rglob("*.jsonl")), ruleset)
    split = {name: [r for r in rows if r.split == name] for name in ("dev", "test")}
    result: dict = dict(angles=list(ANGLES), dev={}, test={}, chosen=None, errors={})
    for strategy in strategies:
        try:
            result["dev"][strategy] = run_strategy(strategy, split["dev"], ruleset)
        except Exception as error:  # 방향 분류 모델을 받지 못하는 경우 등
            result["errors"][strategy] = f"{type(error).__name__}: {error}"[:300]
            print(strategy, "실패", result["errors"][strategy], flush=True)
            continue
        d = result["dev"][strategy]
        print("dev", strategy, f"{d['ocr_final']}/{d['items']} 오식별 {d['ocr_misidentified']} 구매일 {d['date_ok']}/{d['date_total']} "
              f"{d['seconds_per_receipt']:.1f}s", d["by_angle"], flush=True)

    def key(item):
        s, d = item
        return (d["ocr_misidentified"] + d["ocr_date_violation"], -d["ocr_final"], d["seconds_per_receipt"])

    result["chosen"] = min(result["dev"].items(), key=key)[0]
    for strategy in dict.fromkeys(["none", result["chosen"]]):
        result["test"][strategy] = run_strategy(strategy, split["test"], ruleset)
        t = result["test"][strategy]
        print("test", strategy, f"{t['ocr_final']}/{t['items']} 오식별 {t['ocr_misidentified']} 구매일 {t['date_ok']}/{t['date_total']} "
              f"{t['seconds_per_receipt']:.1f}s", t["by_angle"], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "eval" / "reports")
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    parser.add_argument("--name", default="ocr_orientation")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    run(args.out, tuple(args.strategies), args.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
