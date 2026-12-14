"""상품 라벨의 명시적인 재료명만 후보로 제안하며 표준 재료 ID를 만들지 않음."""
import math
import re
import unicodedata

# 공용 정규화 사전과 독립적인 사진 라벨 후보이며 부분 문자열 추측을 피함.
_LABEL_NAMES = (
    '멸치', '콩나물', '소고기', '도라지', '청경채', '고사리', '브로콜리', '우엉',
    '양송이버섯', '양배추', '당근', '닭고기', '부추', '오이', '건새우', '만두',
    '달걀', '가지', '팽이버섯', '마늘', '생강', '대파', '햄', '김치', '새송이버섯',
    '상추', '고등어', '바지락', '홍합', '배추', '양파', '느타리버섯', '파프리카',
    '고추', '깻잎', '돼지고기', '감자', '호박', '무', '연어', '소시지', '냉이',
    '표고버섯', '새우', '낙지', '오징어', '고구마', '두부', '토마토', '미나리', '애호박',
    '우유', '치즈', '요거트', '시금치', '바나나', '사과', '블루베리', '아스파라거스',
)
_ALIASES = {name: name for name in _LABEL_NAMES}
_ALIASES.update({'방울토마토': '방울토마토', '대추방울토마토': '방울토마토',
                 '방울 토마토': '방울토마토', '대추방울 토마토': '방울토마토',
                 '일반토마토': '토마토',
                 '계란': '달걀', '쇠고기': '소고기', '돈육': '돼지고기',
                 '양송이': '양송이버섯', '새송이': '새송이버섯',
                 '팽이': '팽이버섯', '표고': '표고버섯', '느타리': '느타리버섯'})
# 라벨에 명시된 세부명만 보존하고 일반명에서 맛·부위·축종을 추정하지 않음.
_DETAIL_NAMES = (
    '흰우유', '딸기우유', '초코우유', '바나나우유',
    '닭가슴살', '닭다리살', '닭날개', '닭안심',
    '삼겹살', '목살', '앞다리살', '돼지등심', '돼지갈비',
    '소등심', '소안심', '채끝살', '양지', '우둔살',
)
_ALIASES.update({name: name for name in _DETAIL_NAMES})
_ALIASES.update({
    '백색우유': '흰우유', '흰 우유': '흰우유',
    '딸기 우유': '딸기우유', '딸기맛우유': '딸기우유', '딸기맛 우유': '딸기우유',
    '초코 우유': '초코우유', '초콜릿우유': '초코우유', '초코맛우유': '초코우유',
    '바나나 우유': '바나나우유', '바나나맛우유': '바나나우유',
    '닭 가슴살': '닭가슴살', '닭 다리살': '닭다리살', '닭 날개': '닭날개', '닭 안심': '닭안심',
    '닭고기 가슴살': '닭가슴살', '닭고기 다리살': '닭다리살',
    '닭고기 날개': '닭날개', '닭고기 안심': '닭안심',
    '돼지삼겹살': '삼겹살', '돼지 삼겹살': '삼겹살', '돼지고기 삼겹살': '삼겹살',
    '돼지목살': '목살', '돼지 목살': '목살', '돼지고기 목살': '목살',
    '돼지앞다리살': '앞다리살', '돼지 앞다리살': '앞다리살', '돼지고기 앞다리살': '앞다리살',
    '돼지 등심': '돼지등심', '돼지고기 등심': '돼지등심', '돼지 갈비': '돼지갈비', '돼지고기 갈비': '돼지갈비',
    '소 등심': '소등심', '소고기 등심': '소등심', '소 안심': '소안심',
    '소고기 안심': '소안심', '소고기 채끝살': '채끝살', '소고기 양지': '양지',
    '소고기 우둔살': '우둔살',
})
_ORIGIN_PREFIX = r'(?:(?:국내산|국산|유기농|무농약|친환경|수입산)\s*)*'
_ALIAS_PATTERN = re.compile(
    r'(?<![가-힣A-Za-z0-9])' + _ORIGIN_PREFIX + '('
    + '|'.join(re.escape(name) for name in sorted(_ALIASES, key=len, reverse=True))
    + r')(?![가-힣A-Za-z])')
# 사진 라벨 OCR에서만 쓰는 추가 재료명. 영수증 파서는 기존 사전만 쓰도록 분리함(영수증 결과 불변).
# 확장 과일('배'는 한 글자 오탐이 많아 제외)과 DB 재료 기준표(V15)의 포장 상품·곡물·조미료.
_EXTENDED_NAMES = (
    '딸기', '귤', '두유', '그릭요거트', '렌틸콩', '병아리콩', '퀴노아', '오트밀', '메밀면', '대구', '호두',
    '레몬', '바질', '파슬리', '꿀', '간장', '참기름', '들기름', '올리브유', '현미식초', '레몬즙', '김가루',
    '소금', '후추', '참치 통조림', '통밀 식빵', '통밀 또띠아', '다진 마늘', '간 생강', '또띠아', '식빵', '식초',
)
_EXTENDED_ALIASES = dict(_ALIASES)
_EXTENDED_ALIASES.update({name: name for name in _EXTENDED_NAMES})
_EXTENDED_ALIASES.update({
    '감귤': '귤', '밀감': '귤', '참치캔': '참치 통조림', '참치': '참치 통조림', '그릭 요거트': '그릭요거트',
    '또르띠아': '또띠아', '토르티야': '또띠아', '통밀식빵': '통밀 식빵', '통밀또띠아': '통밀 또띠아',
    '소바': '메밀면', '메밀국수': '메밀면', '올리브오일': '올리브유', '레몬주스': '레몬즙',
    '다진마늘': '다진 마늘', '간생강': '간 생강', '조미김가루': '김가루', '현미 식초': '현미식초',
})
# 라벨에서 브랜드·수식어가 붙어 읽히는 경우(손큰토마토, 서울우유, 훈제연어)를 위해 두 글자 이상 재료명은
# 앞에 한글이 붙어도 허용함. 뒤에 붙는 경우(토마토케첩)는 계속 막고, 한 글자 재료(무·햄·꿀·귤)와
# 다른 말의 끝에 흔히 나오는 이름(여러가지의 가지)은 앞말 허용에서 제외함.
_PREFIX_BLOCKED = {'가지'}
_GLUED_NAMES = sorted((name for name in _EXTENDED_ALIASES
                       if len(name.replace(' ', '')) >= 2 and name not in _PREFIX_BLOCKED), key=len, reverse=True)
_EXTENDED_PATTERN = re.compile(
    r'(?:(?<![가-힣A-Za-z0-9])' + _ORIGIN_PREFIX + '('
    + '|'.join(re.escape(name) for name in sorted(_EXTENDED_ALIASES, key=len, reverse=True))
    + r')|(?<![A-Za-z])(' + '|'.join(re.escape(name) for name in _GLUED_NAMES) + r'))(?![가-힣A-Za-z])')
# 원재료·광고 문장은 상품명과 구분하며 텍스트 전체를 반환하지 않음.
_NON_PRODUCT_LINE = re.compile(r'원재료|원료명|알레르기|함유|추출물|향료|맛있|브랜드|상표|증정|구매시|구매 시')


# OCR 텍스트와 문자 신뢰도에서 독립적인 식재료 후보를 추출함.
def extract_label_candidates(lines, extended=False):
    if not isinstance(lines, (list, tuple)) or len(lines) > 128:
        return []
    candidates = {}
    total_length = 0
    for line in lines:
        if not isinstance(line, dict):
            continue
        text, confidence = line.get('text'), line.get('confidence')
        if not isinstance(text, str) or len(text) > 256:
            continue
        total_length += len(text)
        if total_length > 8192:
            break
        if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
                or not math.isfinite(confidence) or not 0 <= confidence <= 1):
            continue
        text = ' '.join(unicodedata.normalize('NFKC', text).split())
        if _NON_PRODUCT_LINE.search(text):
            continue
        pattern, aliases = (_EXTENDED_PATTERN, _EXTENDED_ALIASES) if extended else (_ALIAS_PATTERN, _ALIASES)
        for match in pattern.finditer(text):
            name = aliases[match.group(match.lastindex)]
            previous = candidates.get(name)
            if previous is None or confidence > previous['textConfidence']:
                candidates[name] = {'ingredientName': name, 'textConfidence': float(confidence)}
    return list(candidates.values())

