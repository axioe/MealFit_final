import copy
import json

import pytest

from mealfit_expiry import ExactAliasMatcher, load_rule_table, normalize_text
from mealfit_expiry.matcher import DEFAULT_ALIASES, load_alias_table, parse_alias_table
from mealfit_expiry.rules import DATA_DIR, RulesetError


@pytest.fixture(scope="module")
def table():
    return load_rule_table()


@pytest.fixture(scope="module")
def matcher(table):
    return ExactAliasMatcher(table, load_alias_table(table))


@pytest.mark.parametrize(
    ("raw", "normalized"),
    [
        ("유정란 10구", "유정란"),
        ("우유 1L", "우유"),
        ("국산 다진마늘 200g", "다진마늘"),
        ("딸기우유 200ml", "딸기우유"),
        ("토마토케첩", "토마토케첩"),
        ("훈제연어 150g", "훈제연어"),
        ("*01 유정란 10구 6,980", "유정란"),
        ("1 서울우유 1L 2 2,980", "서울우유"),
        ("[국산] 통감자 1kg", "통감자"),
        ("통감자(국내산) 1.5kg", "통감자"),
        ("두부 300g x2", "두부"),
        ("8801234567890 참치캔 150g*3", "참치캔"),
        ("친환경 시금치 1단", "시금치"),
        ("양파 3kg/망", "양파"),
        ("계란(특란) 30구", "계란"),
        ("그릭 요거트 450g 1 5,900원", "그릭 요거트"),
        ("냉동 새우 500g", "냉동 새우"),
        ("고등어 2마리", "고등어"),
        ("Ｇｒｅｅｋ　요거트", "greek 요거트"),  # 전각 문자 NFKC
        ("", ""),
        ("   ", ""),
    ],
)
def test_normalize(raw, normalized):
    assert normalize_text(raw) == normalized


@pytest.mark.parametrize(
    ("raw", "name", "method"),
    [
        ("유정란 10구", "달걀", "ALIAS"),
        ("계란(특란) 30구", "달걀", "ALIAS"),
        ("우유 1L", "우유", "STANDARD_NAME"),
        ("국산 다진마늘 200g", "다진 마늘", "STANDARD_NAME"),
        ("통밀식빵", "통밀 식빵", "STANDARD_NAME"),
        ("[국산] 통감자 1kg", "감자", "ALIAS"),
        ("참치캔 150g*3", "참치 통조림", "ALIAS"),
        ("소고기 우둔살 600g", "소고기 우둔살", "STANDARD_NAME"),
        ("흰우유 900ml", "우유", "ALIAS"),
    ],
)
def test_matches(matcher, raw, name, method):
    result = matcher.match(normalize_text(raw))
    assert result.ingredient is not None and result.ingredient.name == name
    assert result.method.value == method


@pytest.mark.parametrize(
    "raw",
    ["딸기우유 200ml", "토마토케첩", "훈제연어 150g", "냉동 새우 500g", "서울우유 1L", "방울토마토", "참치", "미등록 상품 A",
     "마늘", "생강", "고추장", ""],
)
def test_processed_or_unknown_items_are_not_linked(matcher, raw):
    """가공식품·브랜드 붙은 표기·59종 밖 재료는 자동 연결하지 않는다."""
    result = matcher.match(normalize_text(raw))
    assert result.ingredient is None
    assert result.method.value == "NONE"


def test_suggestions_do_not_auto_link(matcher):
    result = matcher.match(normalize_text("서울우유 1L"))
    assert result.ingredient is None
    assert [s.name for s in result.suggestions] == ["우유"]


def test_every_standard_name_matches_itself(table, matcher):
    for ingredient in table.ingredients.values():
        result = matcher.match(normalize_text(ingredient.name))
        assert result.ingredient.id == ingredient.ingredient_id
        assert result.method.value == "STANDARD_NAME"


@pytest.fixture()
def raw_aliases():
    return json.loads((DATA_DIR / DEFAULT_ALIASES).read_text(encoding="utf-8"))


def test_alias_file_is_draft_and_consistent(table, raw_aliases):
    aliases = parse_alias_table(raw_aliases, table)
    assert aliases.reference_version == table.reference_version
    assert aliases.alias_version == "aliases-v1-draft"
    assert all(a.status == "provisional" for a in aliases.aliases)
    names = {a.alias for a in aliases.aliases}
    assert {"유정란", "통감자"} <= names
    assert not names & {"딸기우유", "방울토마토", "참치", "훈제연어"}


def test_alias_conflict_rejected(table, raw_aliases):
    data = copy.deepcopy(raw_aliases)
    data["aliases"].append({"alias": "유정란", "ingredientId": 4})
    with pytest.raises(RulesetError, match="두 재료"):
        parse_alias_table(data, table)


def test_alias_shadowing_other_standard_name_rejected(table, raw_aliases):
    data = copy.deepcopy(raw_aliases)
    data["aliases"].append({"alias": "우유", "ingredientId": 43})
    with pytest.raises(RulesetError, match="표준명"):
        parse_alias_table(data, table)


def test_alias_with_noise_rejected(table, raw_aliases):
    data = copy.deepcopy(raw_aliases)
    data["aliases"].append({"alias": "유정란 10구", "ingredientId": 13})
    with pytest.raises(RulesetError, match="정규화"):
        parse_alias_table(data, table)


def test_alias_version_mismatch_rejected(table, raw_aliases):
    data = copy.deepcopy(raw_aliases)
    data["referenceVersion"] = "storage-rules-x"
    with pytest.raises(RulesetError, match="기준표 버전"):
        parse_alias_table(data, table)


def test_alias_unknown_ingredient_rejected(table, raw_aliases):
    data = copy.deepcopy(raw_aliases)
    data["aliases"].append({"alias": "무언가", "ingredientId": 99})
    with pytest.raises(RulesetError, match="기준표에 없습니다"):
        parse_alias_table(data, table)
