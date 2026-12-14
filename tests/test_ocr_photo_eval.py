"""실제 사진 OCR 평가 스크립트(eval/ocr_photo_eval.py) 테스트. 가짜 OCR과 합성 '사진'으로 채점·입출력을 확인한다."""
import csv
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from eval.ocr_photo_eval import load_answers, main, match_photos, PhotoEvalError
from eval.ocr_receipts import receipt_lines, render
from mealfit_expiry import load_ruleset
from tests.test_ocr import LinesEngine

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "eval" / "templates" / "real_receipts_template.csv"


def make_answers(path: Path, ids: list[str]) -> list[str]:
    """템플릿의 예시 영수증 1장을 영수증ID만 바꿔 복제한다."""
    with TEMPLATE.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        base = list(reader)
        fields = reader.fieldnames
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for receipt_id in ids:
            for row in base:
                writer.writerow({**row, "영수증ID": receipt_id})
    return [r["원문"] for r in base]


def save_photo(path: Path, texts: list[str], receipt_id: str, fmt="PNG"):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.open(io.BytesIO(render(receipt_lines(receipt_id, "2026-12-01", texts, 42), "clean", 42, receipt_id)))
    image.convert("RGB").save(path, fmt)


def engine_for(texts, count):
    return LinesEngine([receipt_lines(f"R{i}", "2026-12-01", texts, 42) for i in range(count)])


def test_photo_eval_scores_perfect_engine_and_writes_reports(tmp_path, capsys):
    texts = make_answers(tmp_path / "a.csv", ["EX-001", "EX-002"])
    save_photo(tmp_path / "photos" / "밝음" / "EX-001.png", texts, "EX-001")
    save_photo(tmp_path / "photos" / "어두움" / "ex-002.jpeg", texts, "EX-002", "JPEG")
    out = tmp_path / "out"
    code = main(["--photos", str(tmp_path / "photos"), "--answers", str(tmp_path / "a.csv"), "--out", str(out),
                 "--name", "r"], engine=engine_for(texts, 2))
    assert code == 0
    data = json.loads((out / "r.json").read_text(encoding="utf-8"))
    total = data["total"]
    assert total["receipts"] == 2 and total["items"] == 10
    assert total["paired"] == total["gold_lines"] == 10 and total["extra_lines"] == 0
    assert total["ocr_final"] == total["text_final"] and total["ocr_misidentified"] == 0
    assert set(data["groups"]) == {"밝음", "어두움"}
    md = (out / "r.md").read_text(encoding="utf-8")
    assert "## 폴더(촬영 조건)별 결과" in md and "표본이 작다" in md and "EX-001" in md
    assert "품목 줄 검출" in capsys.readouterr().out


def test_photo_eval_counts_missed_lines_as_failures(tmp_path):
    texts = make_answers(tmp_path / "a.csv", ["EX-001"])
    save_photo(tmp_path / "photos" / "EX-001.png", texts, "EX-001")
    engine = engine_for(texts[:3], 1)  # 마지막 두 품목 줄을 읽지 못하는 OCR
    assert main(["--photos", str(tmp_path / "photos"), "--answers", str(tmp_path / "a.csv"), "--out", str(tmp_path),
                 "--name", "r"], engine=engine) == 0
    total = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["total"]
    assert total["paired"] == 3 and total["gold_lines"] == 5
    assert total["ocr_final"] < total["text_final"]
    assert {f["line_no"] for f in total["failures"]} <= {4, 5}


def test_photo_eval_missing_photo_fails_unless_skipped(tmp_path, capsys):
    texts = make_answers(tmp_path / "a.csv", ["EX-001", "EX-002"])
    save_photo(tmp_path / "photos" / "EX-001.png", texts, "EX-001")
    args = ["--photos", str(tmp_path / "photos"), "--answers", str(tmp_path / "a.csv"), "--out", str(tmp_path),
            "--name", "r"]
    assert main(args, engine=engine_for(texts, 1)) == 1
    assert "EX-002" in capsys.readouterr().err and not (tmp_path / "r.md").exists()
    assert main([*args, "--skip-missing"], engine=engine_for(texts, 1)) == 0
    assert "사진이 없어 평가에서 뺀" in (tmp_path / "r.md").read_text(encoding="utf-8")


def test_photo_eval_unreadable_photo_is_reported_not_fatal(tmp_path):
    texts = make_answers(tmp_path / "a.csv", ["EX-001"])
    (tmp_path / "photos").mkdir()
    (tmp_path / "photos" / "EX-001.jpg").write_bytes(b"not an image")
    assert main(["--photos", str(tmp_path / "photos"), "--answers", str(tmp_path / "a.csv"), "--out", str(tmp_path),
                 "--name", "r"], engine=engine_for(texts, 1)) == 0
    data = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert data["unreadable"][0]["receipt_id"] == "EX-001" and data["total"]["paired"] == 0


def test_match_photos_rejects_duplicates_and_lists_extras(tmp_path):
    for name in ("a/EX-001.png", "b/EX-001.jpg", "EX-009.png"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"x")
    with pytest.raises(PhotoEvalError, match="2장"):
        match_photos(["EX-001"], tmp_path)
    matched, missing, extra = match_photos(["EX-002"], tmp_path)
    assert matched == {} and missing == ["EX-002"] and sorted(p.name for p in extra) == ["EX-001.jpg", "EX-001.png", "EX-009.png"]


def test_load_answers_reports_bad_csv(tmp_path):
    bad = tmp_path / "bad.csv"
    make_answers(bad, ["EX-001"])
    bad.write_text(bad.read_text(encoding="utf-8-sig").replace("달걀,권장 날짜", "달걀,없는상태"), encoding="utf-8-sig")
    with pytest.raises(PhotoEvalError, match="변환 실패"):
        load_answers(bad, load_ruleset())
