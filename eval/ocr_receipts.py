"""평가 데이터의 영수증을 사진처럼 그린다 (OCR 평가용, 정답은 원래 데이터).

품목 행은 실제 영수증처럼 상품명 / 단가 / 수량 / 금액 열로 나눠 그린다.

매장명·사업자번호·카드번호는 모두 가짜 값이다. 같은 seed면 같은 이미지가 나온다.
    clean : 스캔처럼 반듯한 흰 바탕
    photo : 약간 기울임·흐림·잡음·회색 바탕·JPEG 압축
"""
from __future__ import annotations

import io
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_CANDIDATES = (
    Path("C:/Windows/Fonts/malgun.ttf"),
    Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf"),
    Path("/System/Library/Fonts/AppleSDGothicNeo.ttc"),
)
PRICE_TAIL = re.compile(r"\s+\d[\d,]*\s*원?$")
VARIANTS = ("clean", "photo")


def font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    raise FileNotFoundError("한글 글꼴(맑은 고딕·나눔고딕 등)을 찾지 못했습니다.")


def receipt_lines(receipt_id: str, purchase_date: str | None, raw_texts: list[str], seed: int) -> list:
    """영수증 행 목록. 품목 행은 (상품명, 단가, 수량, 금액) 튜플로 두고 열을 맞춰 그린다."""
    rng = random.Random(f"{seed}-{receipt_id}")
    lines: list = ["MealFit 마트 가상점", "사업자 000-00-00000", "서울시 가상구 예시로 1"]
    if purchase_date:
        lines.append(f"{purchase_date.replace('-', '/')} {rng.randint(9, 21):02d}:{rng.randint(0, 59):02d}")
    lines += ["-" * 40, ("상품명", "단가", "수량", "금액"), "-" * 40]
    total = 0
    for text in raw_texts:
        match = PRICE_TAIL.search(text)
        if match:  # 원문에 이미 가격이 있으면 그 값을 쓴다
            name, price = text[:match.start()], int(re.sub(r"\D", "", match.group()))
        else:
            name, price = text, rng.randint(9, 129) * 100
        total += price
        lines.append((name, f"{price:,}", "1", f"{price:,}"))
    lines += ["-" * 40, ("합계", "", "", f"{total:,}"), f"카드승인 ****-****-****-{rng.randint(1000, 9999)}", "감사합니다"]
    return lines


# 열 오른쪽 끝 x 좌표 (단가·수량·금액)
COLUMNS = (500, 580, 720)


def render(lines: list[str], variant: str, seed: int, receipt_id: str) -> bytes:
    rng = random.Random(f"{seed}-{receipt_id}-{variant}")
    face = font(26)
    width, pad, gap = 760, 32, 14
    height = pad * 2 + len(lines) * (26 + gap)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    for i, line in enumerate(lines):
        y = pad + i * (26 + gap)
        if isinstance(line, str):
            draw.text((pad, y), line, fill="black", font=face)
            continue
        draw.text((pad, y), line[0], fill="black", font=face)
        for value, right in zip(line[1:], COLUMNS):
            if value:
                draw.text((right - draw.textlength(value, font=face), y), value, fill="black", font=face)
    if variant == "clean":
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()
    if variant != "photo":
        raise ValueError(variant)
    canvas = Image.new("RGB", (width + 80, height + 80), (178, 172, 160))
    canvas.paste(image, (40, 40))
    canvas = canvas.rotate(rng.uniform(-1.5, 1.5), resample=Image.Resampling.BICUBIC, fillcolor=(178, 172, 160))
    canvas = canvas.filter(ImageFilter.GaussianBlur(0.7))
    gaussian = np.random.default_rng(rng.randrange(2**32)).normal(128, 18, (canvas.height, canvas.width))
    noise = Image.fromarray(gaussian.clip(0, 255).astype("uint8")).convert("RGB")
    canvas = Image.blend(canvas, noise, 0.08)
    buffer = io.BytesIO()
    canvas.save(buffer, format="JPEG", quality=60)
    return buffer.getvalue()
