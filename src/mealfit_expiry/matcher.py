"""표준 재료 식별 (SDD 5.2).

표준명 또는 별칭이 정규화된 원문 전체와 **정확히** 일치하고, 그 대상이 재료 하나일 때만
자동 연결한다. 부분 포함 후보는 화면 제안(suggestions)으로만 쓰고 자동 표준명에 넣지 않는다.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from mealfit_expiry.models import IngredientRef, MatchMethod
from mealfit_expiry.normalize import compact, normalize_text
from mealfit_expiry.rules import DATA_DIR, RuleTable, RulesetError

DEFAULT_ALIASES = "aliases-v1.json"


@dataclass(frozen=True)
class Alias:
    alias: str
    ingredient_id: int
    status: str
    basis: str


@dataclass(frozen=True)
class AliasTable:
    alias_version: str
    reference_version: str
    aliases: tuple[Alias, ...]


@dataclass(frozen=True)
class MatchResult:
    ingredient: IngredientRef | None
    method: MatchMethod
    candidates: tuple[IngredientRef, ...] = ()
    suggestions: tuple[IngredientRef, ...] = ()


class Matcher(Protocol):
    """판정 엔진에 주입하는 식별기. 비교 실험에서 다른 식별 방식으로 바꿔 끼운다."""

    name: str

    def match(self, normalized: str) -> MatchResult: ...


def load_alias_table(table: RuleTable, path: str | Path | None = None) -> AliasTable:
    path = Path(path) if path is not None else DATA_DIR / DEFAULT_ALIASES
    try:
        data = json.loads(path.read_bytes().decode("utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RulesetError(f"별칭 사전을 읽을 수 없습니다: {path}") from error
    return parse_alias_table(data, table)


def parse_alias_table(data: object, table: RuleTable) -> AliasTable:
    if not isinstance(data, dict):
        raise RulesetError("별칭 사전 최상위는 객체여야 합니다")
    version = data.get("aliasVersion")
    if not isinstance(version, str) or not version:
        raise RulesetError("aliasVersion이 비어 있습니다")
    if data.get("referenceVersion") != table.reference_version:
        raise RulesetError(
            f"별칭 사전의 기준표 버전({data.get('referenceVersion')})이 기준표({table.reference_version})와 다릅니다"
        )
    raw_aliases = data.get("aliases")
    if not isinstance(raw_aliases, list):
        raise RulesetError("aliases는 목록이어야 합니다")

    standard_keys = {compact(normalize_text(i.name)): i.ingredient_id for i in table.ingredients.values()}
    seen: dict[str, int] = {}
    aliases = []
    for raw in raw_aliases:
        if not isinstance(raw, dict):
            raise RulesetError("별칭 항목 형식 오류")
        alias, identifier = raw.get("alias"), raw.get("ingredientId")
        if not isinstance(alias, str) or not alias.strip():
            raise RulesetError(f"빈 별칭: {raw!r}")
        if type(identifier) is not int or identifier not in table.ingredients:
            raise RulesetError(f"별칭 {alias!r}의 ingredientId가 기준표에 없습니다: {identifier!r}")
        expected_name = raw.get("ingredientName")
        if expected_name is not None and expected_name != table.ingredients[identifier].name:
            raise RulesetError(f"별칭 {alias!r}: ingredientName이 ID {identifier}와 맞지 않습니다")
        key = compact(normalize_text(alias))
        if key != compact(alias.lower()):
            raise RulesetError(f"별칭 {alias!r}은 정규화하면 {key!r}가 됩니다. 정규화된 형태로 적어 주세요")
        if key in standard_keys and standard_keys[key] != identifier:
            raise RulesetError(f"별칭 {alias!r}이 다른 표준명과 겹칩니다")
        if key in seen and seen[key] != identifier:
            raise RulesetError(f"별칭 {alias!r}이 두 재료({seen[key]}, {identifier})에 걸려 있습니다")
        seen[key] = identifier
        aliases.append(Alias(alias=alias, ingredient_id=identifier,
                             status=str(raw.get("status", "")), basis=str(raw.get("basis", ""))))
    return AliasTable(alias_version=version, reference_version=data["referenceVersion"], aliases=tuple(aliases))


class ExactAliasMatcher:
    """본 모델의 식별기: 표준명·별칭 완전 일치."""

    name = "exact-alias"

    def __init__(self, table: RuleTable, aliases: AliasTable):
        self._refs = {i.ingredient_id: IngredientRef(i.ingredient_id, i.name) for i in table.ingredients.values()}
        self._standard: dict[str, set[int]] = {}
        for ingredient in table.ingredients.values():
            self._standard.setdefault(compact(normalize_text(ingredient.name)), set()).add(ingredient.ingredient_id)
        self._alias: dict[str, set[int]] = {}
        for alias in aliases.aliases:
            self._alias.setdefault(compact(normalize_text(alias.alias)), set()).add(alias.ingredient_id)
        self._suggest_keys = sorted(
            ((k, i) for k, ids in {**self._alias, **self._standard}.items() for i in ids if len(k) >= 2),
            key=lambda pair: (-len(pair[0]), pair[0]),
        )

    def match(self, normalized: str) -> MatchResult:
        key = compact(normalized)
        if not key:
            return MatchResult(None, MatchMethod.NONE)
        for method, index in ((MatchMethod.STANDARD_NAME, self._standard), (MatchMethod.ALIAS, self._alias)):
            ids = index.get(key)
            if not ids:
                continue
            refs = tuple(self._refs[i] for i in sorted(ids))
            if len(refs) == 1:
                return MatchResult(refs[0], method)
            return MatchResult(None, MatchMethod.AMBIGUOUS, candidates=refs)
        return MatchResult(None, MatchMethod.NONE, suggestions=self.suggest(key))

    def suggest(self, key: str, limit: int = 3) -> tuple[IngredientRef, ...]:
        """부분 포함 후보. 자동 연결에 쓰지 않으며 화면에서 수정 선택을 돕는 용도다."""
        found: list[IngredientRef] = []
        for name_key, identifier in self._suggest_keys:
            if name_key in key and self._refs[identifier] not in found:
                found.append(self._refs[identifier])
            if len(found) >= limit:
                break
        return tuple(found)
