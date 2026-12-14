"""OCR 단계: 행 묶기·품목 고르기·구매일·이미지 검사·평가 스크립트. 실제 PaddleOCR는 설치돼 있을 때만."""
import importlib.util
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from eval.evaluate import group_receipts, load_rows
from eval.ocr_eval import cer, evaluate_ocr, pair_lines
from eval.ocr_receipts import receipt_lines, render
from mealfit_expiry import load_ruleset, ocr
from mealfit_expiry.ocr import (Fragment, OcrRow, OcrUnavailable, PaddleOcrEngine, ReceiptImageError,
                                clean_item_text, extract_items, find_purchase_date, group_rows, load_image,
                                model_dir, read_receipt, rec_model)

ROOT = Path(__file__).resolve().parents[1]


def frag(text, x, y, conf=0.99, w=None, h=30):
    return Fragment(text, conf, (x, y, x + (w or 20 * len(text)), y + h))


def rows(*texts):
    return [OcrRow(t, 0.99, i * 40) for i, t in enumerate(texts)]


def test_group_rows_joins_columns_left_to_right():
    out = group_rows([frag("6980", 540, 402), frag("유정란10구", 80, 400), frag("1", 690, 404),
                      frag("우유", 80, 450), frag("2980", 540, 452)])
    assert [r.text for r in out] == ["유정란10구 6980 1", "우유 2980"]


def test_group_rows_min_confidence_and_blank_fragments():
    [row] = group_rows([frag("두부", 80, 100, 0.7), frag("3000", 540, 101, 0.99), frag("  ", 300, 100)])
    assert row.text == "두부 3000" and row.confidence == 0.7


def test_extract_items_uses_region_between_header_and_total():
    result = extract_items(rows("MealFit 마트 가상점", "서울시 가상구 예시로 1", "2026/12/01 15:41",
                                "상품명 단가 수량 금액", "01 유정란 10구 6980 1 6980", "주방세제 1L 3000 1 3000",
                                "1234567890", "카드 할인 -500", "두부 300g 2000 1 2000",
                                "합계 11480", "카드승인 ****-1234", "포인트 적립"))
    assert [i.text for i in result.items] == ["유정란 10구", "주방세제 1L", "두부 300g"]
    assert result.purchase_date == "2026-12-01"
    assert result.excluded == {"outside_item_region": 7, "no_hangul": 1, "non_item": 1}  # 머리글 앞 3 + 머리글 + 합계부터 3


def test_extract_items_without_header_or_total_keeps_all_rows():
    result = extract_items(rows("유정란 10구", "우유 1L"))
    assert [i.text for i in result.items] == ["유정란 10구", "우유 1L"]


@pytest.mark.parametrize(("raw", "expected"), [
    ("01 유정란 10구 6980 1 6980", "유정란 10구"),
    ("이1유정란10구 6980 1 6980", "유정란"),             # 0을 '이'로, 공백 누락
    ("001 P 두부 300g", "두부 300g"),
    ("두부3009 2000 1 2000", "두부"),                    # 300g → 3009
    ("들기름350끼 7800", "들기름"),                      # 350ml → 350끼
    ("[국산]통감자1> 10600", "[국산]통감자"),
    ("참치캔1509*3 10000 1 10000", "참치캔"),
    ("생수 2L x6 5000 1 5000", "생수 2L x6"),
    ("우유", "우유"),
])
def test_clean_item_text(raw, expected):
    assert clean_item_text(raw) == expected


@pytest.mark.parametrize(("text", "expected"), [
    ("2026/12/01 15:41", "2026-12-01"),
    ("2026/12/0115:41", "2026-12-01"),       # 날짜와 시각 사이 공백 누락
    ("202612/01*15:41", "2026-12-01"),       # 연-월 구분자 누락
    ("2026.1.5", "2026-01-05"),
    ("2026년 12월 3일", "2026-12-03"),
    ("2026/13/01", None),
    ("합계 35180", None),
])
def test_find_purchase_date(text, expected):
    assert find_purchase_date(rows(text)) == expected


def _png(size=(400, 300)):
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_load_image_upscales_small_and_rejects_bad_input():
    assert max(load_image(_png((400, 300))).size) == 800  # 최대 2배
    assert load_image(_png((1200, 900))).size == (1200, 900)
    with pytest.raises(ReceiptImageError):
        load_image(b"not an image")
    with pytest.raises(ReceiptImageError):
        load_image(b"")
    buffer = io.BytesIO()
    Image.new("RGB", (10, 10)).save(buffer, format="GIF")
    with pytest.raises(ReceiptImageError):
        load_image(buffer.getvalue())


def test_paddle_engine_reports_missing_models(tmp_path):
    with pytest.raises(OcrUnavailable, match="ocr-setup"):
        PaddleOcrEngine(tmp_path)
    with pytest.raises(OcrUnavailable, match="ocr-setup --rec-model korean_PP-OCRv3_mobile_rec"):
        PaddleOcrEngine(tmp_path, rec_name="korean_PP-OCRv3_mobile_rec")


def test_paddle_engine_requires_orientation_model(tmp_path):
    for name in (ocr.DET_MODEL, ocr.REC_MODEL):  # 검출·인식 모델만 있고 방향 분류기가 없는 이전 설치
        (tmp_path / name).mkdir()
        (tmp_path / name / "inference.pdiparams").write_bytes(b"x")
    with pytest.raises(OcrUnavailable, match=ocr.ORI_MODEL):
        PaddleOcrEngine(tmp_path)


def test_rec_model_allowlist(monkeypatch):
    from mealfit_expiry.ocr import REC_MODEL_ENV, rec_model

    monkeypatch.delenv(REC_MODEL_ENV, raising=False)
    assert rec_model() == "korean_PP-OCRv5_mobile_rec"
    monkeypatch.setenv(REC_MODEL_ENV, "korean_PP-OCRv3_mobile_rec")
    assert rec_model() == "korean_PP-OCRv3_mobile_rec"
    with pytest.raises(OcrUnavailable, match="허용하지 않은"):
        rec_model("../../evil")


def test_renderer_is_deterministic_and_valid():
    lines = receipt_lines("R1", "2026-12-01", ["유정란 10구", "01 우유 1L 2,980"], 42)
    assert ("01 우유 1L", "2,980", "1", "2,980") in lines and lines[-3][0] == "합계"
    for variant in ("clean", "photo"):
        data = render(lines, variant, 42, "R1")
        assert data == render(lines, variant, 42, "R1")
        Image.open(io.BytesIO(data)).verify()


def test_cer_and_pairing():
    assert cer("유정란 10구", "유정란10구") == 0
    assert cer("바나나", "바나냐") == pytest.approx(1 / 3)
    assert pair_lines(["유정란 10구", "두부 300g", "꿀"], ["두부", "유정란"]) == [1, 0, None]


class LinesEngine:
    """그린 영수증의 행을 그대로 돌려주는 가짜 OCR (영수증 순서대로)."""

    name = "fake-perfect"

    def __init__(self, receipts):
        self.queue = list(receipts)

    def read(self, image):
        out = []
        for i, line in enumerate(self.queue.pop(0)):
            cells = [line] if isinstance(line, str) else line
            for x, cell in zip((40, 500, 580, 700), cells):
                if cell:
                    out.append(frag(cell, x, 40 * i))
        return out


def test_evaluate_ocr_with_perfect_engine_matches_text_input():
    ruleset = load_ruleset()
    data = sorted((ROOT / "eval" / "data").rglob("*.jsonl"))
    rows_ = [r for r in load_rows(data, ruleset) if r.split == "test"]
    receipts = [receipt_lines(items[0].receipt_id, receipt.purchase_date, [r.raw_text for r in items], 42)
                for items, receipt in group_receipts(rows_)]
    report = evaluate_ocr(rows_, LinesEngine(receipts), ["clean"], ruleset)["clean"]
    assert report["paired"] == report["gold_lines"] == 51
    assert report["extra_lines"] == 0
    assert report["date_ok"] == report["date_total"]
    assert report["ocr_final"] == report["text_final"]
    assert report["ocr_misidentified"] == 0 and report["ocr_date_violation"] == 0


def test_cli_ocr_command(tmp_path, capsys, monkeypatch):
    import mealfit_expiry.ocr as ocr
    from mealfit_expiry.__main__ import main

    lines = receipt_lines("R1", "2026-12-01", ["유정란 10구", "우유 1L"], 42)

    class Engine(LinesEngine):
        def __init__(self, rec_name=None):
            super().__init__([lines])

    monkeypatch.setattr(ocr, "PaddleOcrEngine", Engine)
    image = tmp_path / "r.png"
    image.write_bytes(render(lines, "clean", 42, "R1"))
    assert main(["ocr", str(image)]) == 0
    out = capsys.readouterr().out
    assert "구매일 후보: 2026-12-01" in out and "유정란 10구" in out


REAL = (importlib.util.find_spec("paddleocr") is not None and (model_dir() / rec_model()).is_dir()
        and (model_dir() / ocr.ORI_MODEL).is_dir())


@pytest.mark.skipif(not REAL, reason="PaddleOCR 또는 OCR 모델이 없음 (pip install -e .[ocr]; ocr-setup)")
def test_real_paddleocr_reads_clean_receipt():
    lines = receipt_lines("R1", "2026-12-01", ["유정란 10구", "흰우유 900ml", "두부 300g", "양파 1.5kg"], 42)
    result = read_receipt(load_image(render(lines, "clean", 42, "R1")), PaddleOcrEngine())
    names = [line.text.split()[0] for line in result.items]
    assert len(result.items) == 4 and result.purchase_date == "2026-12-01"
    assert sum(name in ("유정란", "흰우유", "두부", "양파") for name in names) >= 3
    json.dumps([line.text for line in result.items], ensure_ascii=False)


def test_form_values_fill_text_and_date():
    from datetime import date

    from mealfit_expiry.ocr import OcrLine, ReceiptOcrResult, form_values

    values = form_values(ReceiptOcrResult([OcrLine("유정란 10구", 0.99), OcrLine("두부", 0.6)], "2026-12-01", rows=9))
    assert values["receipt_text"] == "유정란 10구\n두부"
    assert values["purchase_date"] == date(2026, 12, 1)
    assert any("'두부'" in note for note in values["notes"])
    empty = form_values(ReceiptOcrResult([], None))
    assert empty["purchase_date"] is None and any("찾지 못했습니다" in note for note in empty["notes"])


def test_ocr_eval_compares_models(tmp_path):
    from eval.ocr_eval import main as ocr_main

    ruleset = load_ruleset()
    rows_ = [r for r in load_rows(sorted((ROOT / "eval" / "data").rglob("*.jsonl")), ruleset) if r.split == "test"]
    receipts = [receipt_lines(items[0].receipt_id, receipt.purchase_date, [r.raw_text for r in items], 42)
                for items, receipt in group_receipts(rows_)]

    class Broken(LinesEngine):
        """두 번째 품목 줄마다 글자를 망가뜨리는 가짜 OCR."""

        name = "fake-broken"

        def read(self, image):
            out = super().read(image)
            return [Fragment("뷁" + f.text, f.confidence, f.box) if i % 9 == 0 else f for i, f in enumerate(out)]

    engines = {"korean_PP-OCRv5_mobile_rec": LinesEngine(receipts), "korean_PP-OCRv3_mobile_rec": Broken(receipts)}
    assert ocr_main(["--out", str(tmp_path), "--name", "x", "--variants", "clean"], engines=engines) == 0
    assert {p.name for p in tmp_path.iterdir()} == {"x-v5.md", "x-v5.json", "x-v3.md", "x-v3.json",
                                                    "x-compare.md", "x-compare.json"}
    compare = (tmp_path / "x-compare.md").read_text(encoding="utf-8")
    assert "| 항목 | v5 (기본) | v3 | 차이 (v3 − v5) |" in compare
    final = next(line for line in compare.splitlines() if line.startswith("| 최종 결과 일치"))
    assert final.startswith("| 최종 결과 일치 | 92.2% |") and "✗" in final
    data = json.loads((tmp_path / "x-compare.json").read_text(encoding="utf-8"))
    assert set(data["models"]) == set(engines)


@pytest.mark.skipif(not REAL, reason="PaddleOCR 또는 OCR 모델이 없음 (pip install -e .[ocr]; ocr-setup)")
@pytest.mark.parametrize("angle", [90, 180, 270])
def test_real_paddleocr_reads_rotated_receipt(angle):
    lines = receipt_lines("R1", "2026-12-01", ["유정란 10구", "흰우유 900ml", "두부 300g", "양파 1.5kg"], 42)
    image = load_image(render(lines, "clean", 42, "R1")).rotate(angle, expand=True)
    result = read_receipt(image, PaddleOcrEngine())
    names = [line.text.split()[0] for line in result.items]
    assert result.purchase_date == "2026-12-01"
    assert sum(name in ("유정란", "흰우유", "두부", "양파") for name in names) >= 3
