"""영수증 품목 원문 정규화 (SDD 5.1).

숫자·단위·가격·원산지 표기 같은 잡음만 지우고, 상태·가공 의미를 가진 단어(다진, 훈제, 냉동,
조미, ○○맛 등)는 남긴다. 그래야 '딸기우유'가 '우유'로, '훈제연어'가 '연어'로 연결되지 않는다.
"""
from __future__ import annotations

import re
import unicodedata

# 기존 label_ingredient_service._ORIGIN_PREFIX의 단어 목록을 재사용한다.
ORIGIN_WORDS = ("국내산", "국산", "유기농", "무농약", "친환경", "수입산")
_ORIGIN = "|".join(ORIGIN_WORDS)
# 괄호 안에 단독으로 올 때만 지우는 크기 등급. 상태·가공 의미가 없어 식별에 영향이 없다.
_GRADE = "|".join(("왕란", "특란", "대란", "중란", "소란"))

_UNITS = (
    "kg", "g", "mg", "ml", "l", "구", "개입", "개", "입", "팩", "봉지", "봉", "매", "단", "망",
    "송이", "알", "줄", "캔", "병", "ea", "pcs", "pc", "p", "box", "박스", "통", "포기", "근",
    "마리",  # dev 평가 실패 사례(고등어 2마리)에서 추가
)
_UNIT = "|".join(sorted(_UNITS, key=len, reverse=True))

_STEPS: tuple[tuple[re.Pattern[str], str], ...] = (
    # 면세·과세 표시 기호, 앞쪽 순번 (예: "*유정란", "01 우유")
    (re.compile(r"^[*#※]+\s*"), ""),
    (re.compile(r"^\d{1,3}[.)]?\s+"), ""),
    # 바코드
    (re.compile(r"(?<!\d)\d{8,14}(?!\d)"), " "),
    # 가격 (6,980 / 6,980원 / 2980원)
    (re.compile(r"(?<![\d.])\d{1,3}(?:,\d{3})+\s*원?"), " "),
    (re.compile(r"(?<![\d.])\d+\s*원"), " "),
    # 수량·규격 (10구, 1L, 300g, 1.5kg, 2개입, 10ea)
    (re.compile(rf"(?<![a-z])\d+(?:\.\d+)?\s*(?:{_UNIT})(?![a-z가-힣])"), " "),
    # 곱셈 수량 (x2, ×3, *2), 분수 규격 (1/2), 묶음 단위 (/망, /팩)
    (re.compile(r"[x×*]\s*\d+(?![\d.])"), " "),
    (re.compile(r"\d+\s*/\s*\d+"), " "),
    (re.compile(rf"/\s*(?:{_UNIT})(?![a-z가-힣])"), " "),
    # 원산지·인증·달걀 크기 등급만 담긴 괄호와 단어 앞 원산지 (국산다진마늘 → 다진마늘)
    (re.compile(rf"[\[(]\s*(?:{_ORIGIN}|{_GRADE})\s*[\])]"), " "),
    (re.compile(rf"(?:(?<=^)|(?<=\s))(?:(?:{_ORIGIN})\s*)+"), ""),
    # 비게 된 괄호
    (re.compile(r"[\[(]\s*[\])]"), " "),
)
_TRAILING_NUMBERS = re.compile(r"(?:\s+\d+(?:[.,]\d+)*)+$")
_EDGE_PUNCT = re.compile(r"^[\s\-_,./·:;|]+|[\s\-_,./·:;|]+$")
_SPACES = re.compile(r"\s+")


def normalize_text(raw: str) -> str:
    """비교용 정규화 문자열. 단어 사이 공백은 한 칸으로 남긴다."""
    if not isinstance(raw, str):
        return ""
    text = unicodedata.normalize("NFKC", raw).lower()
    text = _SPACES.sub(" ", text).strip()
    for pattern, replacement in _STEPS:
        text = pattern.sub(replacement, text)
        text = _SPACES.sub(" ", text).strip()
    text = _TRAILING_NUMBERS.sub("", text)
    text = _EDGE_PUNCT.sub("", text)
    return _SPACES.sub(" ", text).strip()


def compact(text: str) -> str:
    """띄어쓰기 차이를 무시하는 비교 키 (다진 마늘 == 다진마늘)."""
    return text.replace(" ", "")
