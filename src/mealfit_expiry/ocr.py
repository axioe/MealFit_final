"""영수증 사진 → 품목 줄 (OCR 단계).

    사진 ─(딥러닝 OCR: 글자 영역 검출 + 한국어 글자 인식)─► 글자 조각(text, 신뢰도, 위치)
         ─(행 묶기)─► 영수증 행 ─(품목 행 고르기)─► 품목 원문 줄 + 구매일 후보

OCR은 원문 텍스트만 만든다. 표준 재료 식별과 날짜 판정은 기존 `predict_receipt()`가 그대로 한다.
그래서 사진에서 읽은 줄도 사용자가 화면에서 고친 뒤 예측하며, 판정 결과의 결정성은 유지된다.

엔진은 `OcrEngine` 프로토콜만 따르면 바꿀 수 있다. 기본 엔진 `PaddleOcrEngine`은 기존
MEALFIT_DL_LLM과 같은 PaddleOCR 3.3.2에 PP-OCRv3 검출 + 한국어 PP-OCRv5 인식 모델을 쓴다
(v3 인식 모델과 비교해 흐린 사진에서 더 정확해 기본으로 정함, Drive의 OCR 문서 5장).
읽기 전에 문서 방향 분류기(PP-LCNet_x1_0_doc_ori)로 90°·180°·270° 돌아간 사진을 바로 세운다
(회전 사진 최종 일치 0% → 89.5%, 영수증당 시간은 거의 같음, Drive 보고서 3.3.2).
행 묶기·품목 고르기는 엔진 없이 테스트할 수 있다. 영수증 원문은 저장하지 않는다.
"""
from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

DET_MODEL = "PP-OCRv3_mobile_det"
REC_MODEL = "korean_PP-OCRv5_mobile_rec"  # 기본값. v3보다 약 2배 느리지만 흐린 사진에서 정확
# 비교·교체용으로 허용하는 한국어 인식 모델. 환경 변수 MEALFIT_OCR_REC_MODEL로 고른다.
REC_MODELS = ("korean_PP-OCRv3_mobile_rec", "korean_PP-OCRv5_mobile_rec")
REC_MODEL_ENV = "MEALFIT_OCR_REC_MODEL"
ORI_MODEL = "PP-LCNet_x1_0_doc_ori"  # 문서 방향 분류기(0·90·180·270°), 6.6MB
MODEL_DIR_ENV = "MEALFIT_OCR_MODEL_DIR"
DEFAULT_MODEL_DIR = Path.home() / ".mealfit" / "ocr-models"
MAX_IMAGE_BYTES = 10 * 1024 ** 2
LOW_CONFIDENCE = 0.80

# 품목이 아닌 행: 합계·결제·매장 정보 등 (기존 receipt_parser의 목록을 줄여 사용)
NON_ITEM = re.compile(
    r"합계|합산|총액|소계|결제|승인|카드|현금|거스름|할인|쿠폰|포인트|부가세|과세|면세물품|취소|반품|회원|전화|"
    r"사업자|대표|주소|고객|영수증|감사|적립|매장|매출|상품명|단가|수량|금액|TOTAL|TAX|CASH|VISA", re.I)
# 일(day)은 두 자리면 뒤에 시각이 붙어도 된다: 2026/12/0115:41 (OCR이 공백을 자주 빠뜨림)
# 연-월 구분자가 빠진 경우(202612/01)도 월이 두 자리면 받는다. 월·일 범위는 find_purchase_date가 검사한다.
DATE = re.compile(r"(?<!\d)(20\d{2})\s*(?:[./\-년]\s*(\d{1,2})|(\d{2}))\s*[./\-월]\s*(\d{2}|\d(?!\d))")
# 행 앞 순번 열: 01, 001, 001 P 등. OCR은 0을 '이'·'O'로 읽고 공백을 빠뜨리기도 한다(이1유정란).
ROW_INDEX = re.compile(r"^\s*(?:[0Oo이]?\d{1,2}|\d{3})\s*[Pp]?\s*(?=[가-힣])")
# 상품명 칸에 붙은 규격 꼬리. 한국어 인식 모델은 쉼표·마침표가 없고 영문 단위를 다른 글자로 읽어서
# (300g→3009, 1kg→1k9·1의, 350ml→350끼, 150g*3→1509*3) 정규화가 지우지 못한다.
# 한글 바로 뒤 첫 숫자부터 칸 끝까지 지운다. OCR 결과에만 적용한다(개발용 데이터로 정한 규칙).
SIZE_TAIL = re.compile(r"(?<=[가-힣\])])\d\S*$")
HANGUL = re.compile(r"[가-힣]")
# 행 끝의 숫자 열(단가·수량·금액). 열이 떨어져 있어 행 묶기에서 공백으로 이어진다.
NUMBER_COLUMNS = re.compile(r"(?:\s+-?[\d,]+)+\s*원?\s*$")
# 품목 구간의 시작(열 머리글)과 끝(합계)
ITEM_HEADER = re.compile(r"상품\s*명|품\s*명|품목")
ITEM_END = re.compile(r"합\s*계|총\s*액|결제\s*금액|받을\s*금액")


class OcrUnavailable(RuntimeError):
    """OCR 엔진이나 모델 파일이 준비되지 않았다."""


class ReceiptImageError(ValueError):
    """사진을 읽을 수 없다."""


@dataclass(frozen=True)
class Fragment:
    text: str
    confidence: float
    box: tuple[float, float, float, float]  # x0, y0, x1, y1

    @property
    def cy(self) -> float:
        return (self.box[1] + self.box[3]) / 2

    @property
    def height(self) -> float:
        return max(1.0, self.box[3] - self.box[1])


@dataclass(frozen=True)
class OcrRow:
    text: str
    confidence: float  # 행을 이루는 조각의 최소 신뢰도
    top: float


@dataclass(frozen=True)
class OcrLine:
    text: str
    confidence: float

    @property
    def low_confidence(self) -> bool:
        return self.confidence < LOW_CONFIDENCE


@dataclass
class ReceiptOcrResult:
    items: list[OcrLine]
    purchase_date: str | None
    excluded: dict[str, int] = field(default_factory=dict)
    rows: int = 0
    engine: str = ""

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.items)

    @property
    def low_confidence(self) -> list[OcrLine]:
        return [line for line in self.items if line.low_confidence]


class OcrEngine(Protocol):
    name: str

    def read(self, image: Any) -> list[Fragment]:
        """PIL RGB 이미지 → 글자 조각."""


# --- 행 묶기·품목 고르기 (엔진 무관) ---------------------------------------------------


def group_rows(fragments: list[Fragment]) -> list[OcrRow]:
    """세로 위치가 겹치는 조각을 한 행으로 묶고 왼쪽부터 잇는다."""
    rows: list[list[Fragment]] = []
    for frag in sorted((f for f in fragments if f.text.strip()), key=lambda f: f.cy):
        if rows:
            last = rows[-1]
            center = sum(f.cy for f in last) / len(last)
            height = sum(f.height for f in last) / len(last)
            if abs(frag.cy - center) <= 0.5 * min(height, frag.height):
                last.append(frag)
                continue
        rows.append([frag])
    out = []
    for row in rows:
        row.sort(key=lambda f: f.box[0])
        text = " ".join(f.text.strip() for f in row)
        out.append(OcrRow(unicodedata.normalize("NFC", text), min(f.confidence for f in row), min(f.box[1] for f in row)))
    return out


def find_purchase_date(rows: list[OcrRow]) -> str | None:
    """영수증에 찍힌 첫 날짜(YYYY-MM-DD). 사용자가 화면에서 확인한다."""
    for row in rows:
        match = DATE.search(row.text)
        if match:
            year, month_a, month_b, day = match.groups()
            year, month, day = int(year), int(month_a or month_b), int(day)
            if 1 <= month <= 12 and 1 <= day <= 31:
                return f"{year:04d}-{month:02d}-{day:02d}"
    return None


def row_kind(text: str) -> str:
    """'item' 또는 제외 사유."""
    if not HANGUL.search(text):
        return "no_hangul"
    if NON_ITEM.search(text) or DATE.search(text):
        return "non_item"
    # 식품인지는 여기서 거르지 않는다. 비식품은 판정 엔진이 '재료 확인 필요'로 돌려준다(텍스트 입력과 같게).
    return "item"


def item_region(rows: list[OcrRow]) -> tuple[int, int]:
    """열 머리글 다음부터 첫 합계 행 전까지. 머리글이 없으면 처음부터, 합계가 없으면 끝까지."""
    start = next((i + 1 for i, r in enumerate(rows) if ITEM_HEADER.search(r.text)), 0)
    end = next((i for i, r in enumerate(rows) if i >= start and ITEM_END.search(r.text)), len(rows))
    return start, end


def clean_item_text(text: str) -> str:
    """OCR 품목 행 → 상품명 원문. 뒤의 숫자 열(단가·수량·금액)과 앞 순번을 뺀다."""
    text = NUMBER_COLUMNS.sub("", ROW_INDEX.sub("", text)).strip()
    parts = text.split()
    # 첫 칸(상품명)에 붙은 규격 꼬리만 정리하고 뒤의 가격 열은 그대로 둔다.
    if parts:
        head = SIZE_TAIL.sub("", parts[0]) or parts[0]
        text = " ".join([head, *parts[1:]])
    return text


def extract_items(rows: list[OcrRow], engine: str = "") -> ReceiptOcrResult:
    items, excluded = [], {}
    start, end = item_region(rows)
    excluded_outside = start + (len(rows) - end)
    if excluded_outside:
        excluded["outside_item_region"] = excluded_outside
    for row in rows[start:end]:
        kind = row_kind(row.text)
        if kind != "item":
            excluded[kind] = excluded.get(kind, 0) + 1
            continue
        items.append(OcrLine(clean_item_text(row.text), round(row.confidence, 4)))
    return ReceiptOcrResult(items, find_purchase_date(rows), excluded, len(rows), engine)


def read_receipt(image: Any, engine: OcrEngine) -> ReceiptOcrResult:
    return extract_items(group_rows(engine.read(image)), engine.name)


def form_values(result: ReceiptOcrResult) -> dict:
    """화면 입력란에 채울 값. 사용자가 확인·수정한 뒤 예측한다."""
    from datetime import date

    notes = [f"사진에서 행 {result.rows}개를 읽어 품목 {len(result.items)}개를 찾았습니다. 원본과 비교해 고쳐 주세요."]
    if result.low_confidence:
        notes.append("글자 인식 신뢰도가 낮은 줄: " + ", ".join(f"'{line.text}'" for line in result.low_confidence))
    if result.purchase_date:
        notes.append(f"구매일 {result.purchase_date}을(를) 사진에서 읽었습니다. 맞는지 확인해 주세요.")
    else:
        notes.append("사진에서 구매일을 찾지 못했습니다. 영수증을 보고 직접 고르거나 비워 두세요.")
    return dict(receipt_text=result.text,
                purchase_date=date.fromisoformat(result.purchase_date) if result.purchase_date else None,
                notes=notes)


def load_image(data: bytes) -> Any:
    """업로드 바이트 → 방향을 바로잡은 RGB 이미지. JPEG·PNG, 10MiB 이하."""
    import io

    from PIL import Image, ImageOps, UnidentifiedImageError

    if not data or len(data) > MAX_IMAGE_BYTES:
        raise ReceiptImageError("10MiB 이하 JPEG·PNG 사진을 올려 주세요.")
    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.format not in ("JPEG", "PNG") or source.width * source.height > 16_000_000:
                raise ReceiptImageError("JPEG·PNG 사진을 올려 주세요(최대 1,600만 화소).")
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise ReceiptImageError("사진을 읽을 수 없습니다. JPEG·PNG 파일인지 확인해 주세요.") from None
    # 작은 사진은 글자가 작아 인식이 떨어지므로 최대 2배 확대한다.
    if max(image.size) < 960:
        scale = min(2.0, 960 / max(image.size))
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
    return image


# --- PaddleOCR 엔진 --------------------------------------------------------------


def model_dir() -> Path:
    return Path(os.environ.get(MODEL_DIR_ENV) or DEFAULT_MODEL_DIR)


def rec_model(name: str | None = None) -> str:
    name = name or os.environ.get(REC_MODEL_ENV) or REC_MODEL
    if name not in REC_MODELS:
        raise OcrUnavailable(f"허용하지 않은 인식 모델입니다: {name} (가능: {', '.join(REC_MODELS)})")
    return name


class PaddleOcrEngine:
    """PaddleOCR 3.x, CPU. 모델은 `python -m mealfit_expiry ocr-setup`으로 한 번 받아 둔다."""

    def __init__(self, models: Path | None = None, rec_name: str | None = None):
        models = Path(models or model_dir())
        rec_name = rec_model(rec_name)
        det, rec, ori = models / DET_MODEL, models / rec_name, models / ORI_MODEL
        missing = [d.name for d in (det, rec, ori) if not (d / "inference.pdiparams").is_file()]
        if missing:
            raise OcrUnavailable(f"OCR 모델 파일이 없습니다({', '.join(missing)}). "
                                 f"`python -m mealfit_expiry ocr-setup --rec-model {rec_name}`을 먼저 실행해 주세요.")
        # 모델은 로컬 파일만 쓴다. 시작할 때 모델 저장소 접속 확인을 하지 않게 한다.
        os.environ.setdefault("DISABLE_MODEL_SOURCE_CHECK", "True")
        try:
            from paddleocr import PaddleOCR
        except ImportError:
            raise OcrUnavailable("PaddleOCR가 설치되지 않았습니다. `pip install -e \".[ocr]\"`로 설치해 주세요.") from None
        self.name = f"paddleocr:{DET_MODEL}+{rec_name}"
        self._ocr = PaddleOCR(
            text_detection_model_name=DET_MODEL, text_detection_model_dir=str(det),
            text_recognition_model_name=rec_name, text_recognition_model_dir=str(rec),
            doc_orientation_classify_model_name=ORI_MODEL, doc_orientation_classify_model_dir=str(ori),
            use_doc_orientation_classify=True, use_doc_unwarping=False, use_textline_orientation=False,
            device="cpu", text_det_limit_side_len=1600, text_det_limit_type="max")

    def read(self, image: Any) -> list[Fragment]:
        import numpy as np

        out = []
        for page in self._ocr.predict(np.asarray(image)[:, :, ::-1]):  # RGB → BGR
            for text, score, poly in zip(page["rec_texts"], page["rec_scores"], page["rec_polys"]):
                xs, ys = [float(p[0]) for p in poly], [float(p[1]) for p in poly]
                out.append(Fragment(str(text), float(score), (min(xs), min(ys), max(xs), max(ys))))
        return out


def setup_models(target: Path | None = None, rec_name: str | None = None) -> Path:
    """PaddleOCR 공식 저장소에서 검출·인식·방향 분류 모델을 받아 target에 둔다(최초 1회)."""
    target = Path(target or model_dir())
    rec_name = rec_model(rec_name)
    try:
        from paddleocr import DocImgOrientationClassification, TextDetection, TextRecognition
    except ImportError:
        raise OcrUnavailable("PaddleOCR가 설치되지 않았습니다. `pip install -e \".[ocr]\"`로 설치해 주세요.") from None
    import shutil

    for name, cls in ((DET_MODEL, TextDetection), (rec_name, TextRecognition), (ORI_MODEL, DocImgOrientationClassification)):
        dest = target / name
        if (dest / "inference.pdiparams").is_file():
            continue
        model = cls(model_name=name)  # 공식 경로에서 받아 PaddleX 캐시에 저장
        source = Path(getattr(model, "model_dir", "") or Path.home() / ".paddlex" / "official_models" / name)
        if not (source / "inference.pdiparams").is_file():
            raise OcrUnavailable(f"{name} 모델을 받지 못했습니다.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, dest, dirs_exist_ok=True)
    return target
