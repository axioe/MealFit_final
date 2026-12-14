# MealFit 식재료 권장 보관 날짜 예측 모델 — SDD (Software Design Document)

| 항목 | 내용 |
|---|---|
| 문서 버전 | v0.1 (초안) |
| 작성일 | 2026-12-14 |
| 대상 저장소 | `axioe/MealFit_final` (현재 빈 저장소, 본 문서 기준으로 신규 구성) |
| 근거 문서 | ① MealFit 식재료 권장 보관 날짜 예측 모델 PRD v0.1 (2026-12-14) ② MealFit 소비기한 조사 노트 v0.1 (2026-12-14) |
| 재사용 자산 | `axioe/MEALFIT_DL_LLM` @ `fc170d7eec0a707925de64eee811efd04c26c32a` — `storage_rules.json`, `storage_rule_service.py`, `label_ingredient_service.py`, `docs/expiry-prediction.md` |
| 기준표 버전 | `storage-rules-20261202-v2` (표준 59종 = 조건부 날짜 50종 + 안내 9종) |
| 개발 기간 | 2일 스프린트 (PRD 일정 준수) |

---

## 1. 목적과 범위

### 1.1 목적
영수증에서 추출된 **품목 원문**과 사용자가 확인한 **보관 조건**을 입력받아,
1. 원문을 59종 **표준 식재료**에 연결하고,
2. 기준표(가이드라인)에 따른 **권장 보관 날짜** 또는 **다음에 확인할 정보(안내)** 를

결정적으로(deterministic) 반환하는 독립 실행형 예측 모델을 만든다. 기획자는 Streamlit 한 화면에서 결과를 검수한다.

### 1.2 이번 스프린트 인도 범위 (In scope)
| 산출물 | 내용 |
|---|---|
| 예측 모델 패키지 | `mealfit_expiry` — 여러 품목을 받아 입력 순서대로 한 행씩 결과 반환. Streamlit 없이 함수/CLI로 호출 가능 |
| Streamlit 시연 화면 | 텍스트 붙여넣기 → 품목별 조건 선택 → 예측 → 수동 수정 → 재계산. 자동 판정과 수정 결과 대조 |
| 평가 자료 | 인수 사례 7건 자동 테스트, 개발/평가 데이터 분리, 자동 채점 스크립트, 성능표·실패 사례 리포트, 로컬 실행 가이드 |

### 1.3 범위 외 (Out of scope, 후속)
사진 업로드·실시간 OCR 연결, 신규 모델 학습, 사용자 계정, 재고 DB 저장, 운영 배포, Spring/React 연동.

### 1.4 용어
| 용어 | 정의 |
|---|---|
| 제품 표시 기한 | 포장에 인쇄된 날짜(소비기한·유통기한·품질유지기한 등). 모델이 계산하지 않고 그대로 기록 |
| 권장 보관 날짜 | 가정 보관 규칙(기준표)으로 계산한 날짜. **소비기한이 아님** |
| 표준 식재료 | 기준표의 59종 (`ingredientId` 1~59) |
| 검증된 별칭 | 기획자가 승인한, 표준 재료 하나에만 대응하는 영수증 표기 (예: `유정란` → 달걀) |
| 기준일(anchor) | 기간을 더하는 시작일. v2 기준표의 모든 규칙은 `STOCKED_ON_COLD_STORAGE_START`(구입 후 바로 보관을 시작한 날) |
| 자동 판정 | 사용자 수정 없이 모델이 처음 낸 결과. **평가는 자동 판정만 채점** |

---

## 2. 설계 원칙

1. **결정성** — 같은 입력 + 같은 기준표 버전 + 같은 별칭 버전 → 같은 결과. 코어 로직은 `date.today()`, 난수, 네트워크, 환경 변수에 의존하지 않는다. "오늘"이 필요한 검증은 호출자가 `as_of`로 주입한다.
2. **보수적 판정** — 근거가 없으면 날짜를 만들지 않는다. 모호하면 "확인 필요"를 반환한다. 날짜를 내면 안 되는 품목에 날짜를 내는 것이 가장 나쁜 오류다.
3. **행 단위 격리** — 한 행의 실패(잘못된 날짜, 미식별 등)가 다른 행의 처리를 막지 않는다. 예외는 행 결과로 변환한다.
4. **화면은 얇게** — Streamlit은 입력 수집과 표시만 하고 모든 판정은 `mealfit_expiry.predict_receipt()`가 한다. 화면과 함수 결과가 같아야 한다(패리티 테스트로 보증).
5. **근거 추적성** — 날짜를 낸 행은 규칙 ID, 기간 범위·단위, 기준일, 적용 조건, 출처, 기준표 버전을 항상 함께 반환한다.
6. **기존 자산 재사용** — 기준표 JSON과 날짜 계산 로직(`period_dates`)은 출처 커밋을 고정해 가져오고, 수정 시 차이를 문서화한다.

---

## 3. 시스템 구성

```
┌─────────────────────────────┐        ┌──────────────────────────────┐
│ app/streamlit_app.py        │        │ CLI / pytest / eval          │
│  - 입력 폼, 결과 표, 수정 UI │        │  python -m mealfit_expiry ...│
└──────────────┬──────────────┘        └──────────────┬───────────────┘
               │ ReceiptInput                         │
               ▼                                      ▼
┌────────────────────────────────────────────────────────────────────┐
│ mealfit_expiry.engine.predict_receipt(receipt, *, ruleset)         │
│   for each line:                                                   │
│     normalize ─► match ─► decide(label → guidance → condition →    │
│                                  anchor → date)                    │
└───────┬───────────────┬───────────────┬────────────────────────────┘
        ▼               ▼               ▼
  normalize.py      matcher.py      rules.py + dates.py
  (원문 정규화)     (표준명/별칭)    (기준표 로드·검증, 달력 계산)
        │               │               │
        └───────► data/aliases-v1.json  data/storage-rules-20261202-v2.json
```

### 3.1 저장소 구조 (제안)

```
MealFit_final/
├─ pyproject.toml               # Python 3.12, 의존성: streamlit, pytest
├─ README.md                    # 로컬 실행 방법 요약
├─ docs/
│  ├─ SDD.md                    # 본 문서
│  └─ ASSETS.md                 # 재사용 자산 출처 커밋·SHA-256·변경 내역
├─ src/mealfit_expiry/
│  ├─ __init__.py               # predict_receipt, predict_item, load_ruleset 공개
│  ├─ __main__.py               # CLI 진입점
│  ├─ models.py                 # 입력/출력 dataclass, Enum
│  ├─ normalize.py              # 원문 정규화
│  ├─ matcher.py                # 표준 재료 식별
│  ├─ rules.py                  # 기준표·별칭 로드 및 무결성 검증
│  ├─ dates.py                  # 일·주·월·년 달력 계산 (기존 period_dates 이식)
│  ├─ engine.py                 # 판정 파이프라인
│  └─ data/
│     ├─ storage-rules-20261202-v2.json   # 원본 바이트 그대로 반입
│     └─ aliases-v1.json                  # 검증된 별칭 사전
├─ app/
│  └─ streamlit_app.py
├─ eval/
│  ├─ evaluate.py               # 채점 → 성능표/실패 사례
│  ├─ data/
│  │  ├─ dev/                   # 개발용 (규칙·별칭 튜닝에 사용 가능)
│  │  ├─ test/                  # 평가용 (튜닝 금지, 영수증 단위 분리)
│  │  └─ synthetic/             # 합성 입력 (실제와 별도 집계)
│  └─ reports/                  # 실행 결과(성능표 md/json)
└─ tests/
   ├─ test_acceptance.py        # PRD 인수 사례 7건
   ├─ test_normalize.py
   ├─ test_matcher.py
   ├─ test_dates.py
   ├─ test_engine.py
   ├─ test_ruleset.py
   └─ test_streamlit_parity.py  # 화면 = 함수 결과 검증
```

---

## 4. 데이터 설계

### 4.1 기준표 (`storage-rules-20261202-v2.json`) — 재사용, 수정 없음
확인된 구조(출처 커밋 기준):

- 최상위: `schemaVersion`, `referenceVersion`, `checkedOn`, `selectionPolicy`(=`MINIMUM_OF_PUBLISHED_RANGE`), `temperatureRestriction`, `sources`(12개), `ingredients`(59), `counts`
- `ingredients[]`: `ingredientId`, `ingredientName`, `status`(`PARTIAL` | `GUIDANCE_ONLY`), `rules[]`, `review.reason`, `guidance{type, message, sourceIds, conditions}`
- `rules[]`: `ruleId`, `storageLocation`(`FRIDGE`|`FREEZER`|`PANTRY`), `foodState`, `stateLabel`, `isOpened`(현재 모두 false), `durationMin/Max`, `durationUnit`(`Days`|`Weeks`|`Months`|`Years`), `periodAnchor`(현재 모두 `STOCKED_ON_COLD_STORAGE_START`), `anchorCondition`, `conditions[]`, `limitations[]`, `sourceIds[]`, 선택 `minTemperatureC/maxTemperatureC`
- `guidance.type`: `STORAGE_CONDITION_REQUIRED`(50), `PRODUCT_LABEL`(5: 두유·우유·다진 마늘·김가루·간 생강), `NO_FIXED_PERIOD`(2: 물·소금), `CONDITION_SPECIFIC`(1: 깻잎), `OPENING_DATE_REQUIRED`(1: 들기름)

**설계상 중요한 성질 (로드 시 검증):**
- 한 재료 안에서 `storageLocation`은 중복되지 않는다 → **보관 장소가 정해지면 적용 후보 규칙은 0개 또는 1개**. (v2에서 확인됨. 위반 시 로드 실패)
- `status=GUIDANCE_ONLY` ⇔ `rules=[]`.
- 모든 규칙은 `0 < durationMin ≤ durationMax`, 단위 유효, `sourceIds`가 `sources`에 존재.

**반입 방법:** 원본 커밋에서 바이트 그대로 복사하고(`git show <commit>:path > file`, PowerShell 리다이렉트 금지 — UTF-8 BOM이 붙음), `docs/ASSETS.md`와 `rules.py`에 SHA-256을 고정한다. 로더는 `utf-8-sig`로 읽어 BOM 유무에 견고하게 한다.

### 4.2 별칭 사전 (`aliases-v1.json`) — 신규
```json
{
  "aliasVersion": "aliases-v1",
  "referenceVersion": "storage-rules-20261202-v2",
  "aliases": [
    {"alias": "유정란", "ingredientId": 13, "verifiedBy": "planner", "note": "껍질째 생달걀 판매명"},
    {"alias": "계란",   "ingredientId": 13, "verifiedBy": "planner"},
    {"alias": "참치캔", "ingredientId": 17, "verifiedBy": "planner"}
  ]
}
```
- 키는 **정규화된 문자열**(4.3/5.1 규칙 적용 후)로 저장한다.
- 하나의 별칭은 정확히 하나의 `ingredientId`에 대응한다. 같은 별칭이 두 재료에 걸리면 로드 실패.
- 표준명 59개는 자동으로 별칭 집합에 포함된다(띄어쓰기 제거 변형 포함: `다진마늘` → 다진 마늘).
- 초기 후보는 기존 `label_ingredient_service._EXTENDED_ALIASES` 중 **목적지가 59종 표준명인 것만** 추린다(예: 계란, 참치캔, 소바, 메밀국수, 올리브오일, 다진마늘, 간생강, 통밀식빵, 그릭 요거트, 양송이, 느타리). 59종 밖으로 가는 별칭(소고기, 귤 등)과 의미가 넓은 별칭(`참치` → 참치 통조림: 생참치와 구분 불가)은 **제외**한다.
- 영수증용 신규 별칭(유정란 등)은 1일 차 오전 기획자가 전달하는 "대표 품목 표기"로 확정한다(→ 11장 미결 사항).
- **구현 현황(1일 차 오후):** 기획자 목록을 받기 전이라 `aliasVersion=aliases-v1-draft`로 32개 별칭을 모두 `status: provisional`로 넣었다. 각 항목에 근거(`basis`)를 적었고, 승인되면 `aliases-v1`로 올린다. 로더는 별칭 충돌·다른 표준명 가림·정규화되지 않은 표기·기준표 버전 불일치를 거부한다.

### 4.3 입력 모델 (`models.py`)

```python
class StorageLocation(str, Enum):  FRIDGE, FREEZER, PANTRY, UNKNOWN
class LabelDateKind(str, Enum):    USE_BY(소비기한), SELL_BY(유통기한), BEST_BEFORE(품질유지기한), UNKNOWN

@dataclass(frozen=True)
class ItemInput:
    raw_text: str                                  # 영수증 품목 원문 한 줄
    storage_location: StorageLocation = UNKNOWN    # 냉장·냉동·실온·모름
    condition_confirmed: bool | None = None        # 규칙의 상태·조건(stateLabel + conditions)에 해당함을 사용자가 확인
    storage_started_on_purchase: bool | None = None  # 구매 직후 해당 장소에 보관 시작했는가
    anchor_date: str | None = None                 # 구매 직후가 아니면 실제 보관 시작일 (YYYY-MM-DD)
    label_date: str | None = None                  # 포장 표시 기한 (선택)
    label_date_kind: LabelDateKind = UNKNOWN       # 표시 날짜의 종류 (선택)
    override_ingredient_id: int | None = None      # 사용자가 수정한 표준 재료 (선택)

@dataclass(frozen=True)
class ReceiptInput:
    items: list[ItemInput]
    purchase_date: str | None = None               # 공통 구매일 YYYY-MM-DD, 미확인이면 None
    as_of: str | None = None                       # 미래 날짜 검증용 기준일. None이면 미래 검증 생략
```

> **상태(state) 입력 방식:** v2 기준표는 (재료, 보관 장소)당 규칙이 최대 1개이므로, 사용자가 `foodState`를 고르는 대신 **보관 장소를 고르면 해당 규칙의 상태·조건을 화면에 보여주고 "해당함" 확인**을 받는다. 예: 달걀 + 냉장 → "껍질째 생달걀 / 0~4°C 연속 냉장 / 냉동·해동·조리 이력 없음"에 체크. 기준표가 같은 장소에 여러 상태를 갖게 되면(차기 버전) `food_state` 선택 입력을 추가한다(인터페이스 확장 지점).

### 4.4 출력 모델

```python
class Status(str, Enum):
    LABEL_DATE             # 제품 표시 기한을 그대로 표시
    RECOMMENDED_DATE       # 규칙으로 권장 보관 날짜 계산
    GUIDANCE_ONLY          # 날짜 없이 기준표 사유 안내 (우유·들기름 등 9종)
    NEEDS_INGREDIENT       # 재료 확인 필요 (후보 0개 또는 2개 이상)
    NEEDS_INPUT            # 보관 장소·조건 확인·구매일/기준일 등 입력 요청
    NO_RULE_FOR_CONDITION  # 해당 조건 기준 없음 (예: 달걀 냉동)
    INVALID_INPUT          # 잘못된 날짜 형식·논리 오류 → 해당 행 수정 요청

@dataclass(frozen=True)
class ItemResult:
    line_no: int
    raw_text: str
    normalized_text: str
    auto_ingredient: IngredientRef | None          # 자동 표준명 (수정과 무관하게 항상 계산)
    match_method: str                              # STANDARD_NAME | ALIAS | NONE | AMBIGUOUS
    candidates: list[IngredientRef]                # 모호할 때의 후보
    applied_ingredient: IngredientRef | None       # 판정에 실제 사용한 표준명
    is_user_override: bool                         # 사용자 수정 여부
    status: Status
    reason_code: str                               # 아래 7.2 표
    message: str                                   # 화면 표시 문구 (안내·요청)
    missing_fields: list[str]                      # NEEDS_INPUT일 때 요청 필드
    date: str | None                               # 표시할 날짜 (LABEL_DATE / RECOMMENDED_DATE만)
    date_source: str | None                        # PRODUCT_LABEL | STORAGE_RULE
    label_date_kind: str | None
    rule: RuleApplication | None                   # RECOMMENDED_DATE일 때 근거
    guidance_type: str | None                      # 기준표 guidance.type
    sources: list[Source]
    reference_version: str
    alias_version: str

@dataclass(frozen=True)
class RuleApplication:
    rule_id: str; state_label: str; storage_location: str
    duration_min: int; duration_max: int; duration_unit: str   # 예: 21, 35, Days / 1, 2, Months
    anchor_type: str                     # PURCHASE_DATE | USER_ANCHOR_DATE
    anchor_date: str
    min_date: str; max_date: str         # 권장 날짜 = min_date
    conditions: list[str]; limitations: list[str]
    selection_policy: str                # MINIMUM_OF_PUBLISHED_RANGE
```

`ItemResult`는 `to_dict()`로 JSON 직렬화 가능해야 하며(CLI·평가·패리티 비교에 사용), 키 순서와 리스트 순서는 고정한다.

---

## 5. 처리 로직 상세

### 5.1 정규화 (`normalize.py`)
목표: 숫자·단위·잡음은 제거하되 **가공식품 의미는 보존**.

순서:
1. `unicodedata.normalize('NFKC')`, 앞뒤 공백 제거, 연속 공백 1칸, 라틴 문자 소문자화.
2. 영수증 잡음 제거(줄 단위 정규식):
   - 앞쪽 품번/순번: `^\d{1,3}[.)]?\s+`, 13자리 바코드 `\b\d{8,14}\b`
   - 가격: `\d{1,3}(,\d{3})+\s*원?`, 끝자리 금액 열
   - 수량·규격: `\d+(\.\d+)?\s*(구|개입|개|입|팩|봉|kg|g|ml|l|매|단|망|송이|알|줄|캔|병|ea|p|통|포기|근|마리…)`, `[x×*]\s*\d+`, `\d+\s*/\s*\d+`, 묶음 단위 `/망`·`/팩` (`마리`는 dev 평가 실패 사례에서 추가)
   - 괄호 안 달걀 크기 등급만 있는 경우 `(특란)`, `(왕란)` 제거
   - 원산지·인증 접두어: `국내산|국산|유기농|무농약|친환경|수입산` (기존 `_ORIGIN_PREFIX` 재사용), 이들만 담긴 괄호 `[국산]`, `(국내산)`
3. **제거하지 않는 것**: `다진`, `간`, `훈제`, `냉동`, `조미`, `볶음`, `맛`, `우유`가 붙은 복합어 등 상태·가공 의미 단어. 괄호 안이라도 위 2의 목록이 아니면 보존.
4. 결과가 빈 문자열이면 `normalized_text=""` → 식별 단계에서 `NEEDS_INGREDIENT`.
5. 비교 키: 정규화 문자열과 그 공백 제거형 두 가지.

| 원문 | 정규화 | 식별 |
|---|---|---|
| `유정란 10구` | `유정란` | 달걀 (ALIAS) |
| `우유 1L` | `우유` | 우유 (STANDARD_NAME) |
| `국산 다진마늘 200g` | `다진마늘` | 다진 마늘 |
| `딸기우유 200ml` | `딸기우유` | NEEDS_INGREDIENT (우유로 연결하지 않음) |
| `토마토케첩` | `토마토케첩` | NEEDS_INGREDIENT |
| `훈제연어 150g` | `훈제연어` | NEEDS_INGREDIENT (생연어 규칙 적용 금지) |

### 5.2 표준 재료 식별 (`matcher.py`)
PRD: "표준명 또는 검증된 별칭이 **한 재료와 일치할 때만** 자동 연결."

1. 비교 키가 표준명(59)과 **완전 일치** → `STANDARD_NAME`.
2. 아니면 검증된 별칭과 **완전 일치** → `ALIAS`.
3. 일치 대상이 2개 이상(설계상 로드 검증으로 막지만 방어 코드 유지) → `AMBIGUOUS`, `candidates` 채움.
4. 일치 없음 → `NONE`.
5. 부분 문자열·유사도 매칭은 **자동 연결에 사용하지 않는다.** 단, UI 편의를 위해 부분 포함 후보를 `candidates`에 "제안"으로만 넣을 수 있다(자동 표준명에는 반영하지 않음, 채점 영향 없음).

사용자 수정(`override_ingredient_id`)이 있으면 `applied_ingredient = override`, `is_user_override = True`. 59종 밖 ID는 `INVALID_INPUT`.

### 5.3 판정 파이프라인 (`engine.py`)
PRD의 우선순위(표시 기한 → 재료 식별 → 조건 확인 → 날짜 계산)를 그대로 구현한다. 식별(5.2)은 표시 기한이 있어도 **항상 먼저 계산**해 자동 표준명을 결과에 남긴다(평가 지표용).

```
predict_item(item, purchase_date, as_of):
  norm  = normalize(item.raw_text)
  auto  = match(norm)
  applied = override or auto

  # [1] 표시 기한 우선
  if item.label_date is not None:
      d = parse_date(item.label_date)                  # 실패 → INVALID_INPUT(LABEL_DATE_INVALID, missing=[label_date])
      return LABEL_DATE(date=d, date_source=PRODUCT_LABEL, label_date_kind=item.label_date_kind)
             # kind=UNKNOWN이면 message에 "포장의 날짜 종류(소비기한/유통기한 등)를 확인해 주세요" 부가

  # [2] 재료 식별
  if applied is None: return NEEDS_INGREDIENT(INGREDIENT_UNMATCHED | INGREDIENT_AMBIGUOUS)
  entry = ruleset[applied.id]

  # [3] 조건 확인
  if entry.status == GUIDANCE_ONLY:
      return GUIDANCE_ONLY(reason_code=guidance.type, message=entry.guidance.message, sources=...)
  if item.storage_location == UNKNOWN:
      return NEEDS_INPUT(STORAGE_LOCATION_REQUIRED, missing=[storage_location])
  rule = entry.rule_for(item.storage_location)        # 0 또는 1개
  if rule is None:
      return NO_RULE_FOR_CONDITION(message=entry.guidance.message)   # "선택한 보관 방법의 기준이 없습니다…"
  if item.condition_confirmed is not True:
      return NEEDS_INPUT(CONDITION_CONFIRMATION_REQUIRED, missing=[condition_confirmed],
                         message=f"{rule.stateLabel} 기준입니다. 조건을 확인해 주세요", rule 미리보기 포함)
      # condition_confirmed == False(해당 안 함)이면 NO_RULE_FOR_CONDITION(CONDITION_NOT_MET)

  # [4] 기준일 결정 (rule.periodAnchor == STOCKED_ON_COLD_STORAGE_START)
  if item.storage_started_on_purchase is True:
      if purchase_date is None: return NEEDS_INPUT(PURCHASE_DATE_REQUIRED, missing=[purchase_date])
      anchor, anchor_type = parse(purchase_date), PURCHASE_DATE
  elif item.anchor_date is not None:
      anchor, anchor_type = parse(item.anchor_date), USER_ANCHOR_DATE
      # purchase_date가 있으면 anchor >= purchase_date 이어야 함 → 아니면 INVALID_INPUT
  else:
      return NEEDS_INPUT(ANCHOR_DATE_REQUIRED, missing=[storage_started_on_purchase, anchor_date])
  if as_of and anchor > as_of: return INVALID_INPUT(ANCHOR_DATE_IN_FUTURE)

  # [5] 날짜 계산
  min_d, max_d = period_dates(rule, anchor)            # 월·년은 달력·말일, 주=7일
  return RECOMMENDED_DATE(date=min_d, rule=RuleApplication(..., min_date=min_d, max_date=max_d))
```

`predict_receipt()`는 공통 `purchase_date` 형식을 먼저 검증한다. 형식이 잘못되면 **구매일을 기준일로 써야 하는 행만** `INVALID_INPUT(PURCHASE_DATE_INVALID)`이 되고, 표시 기한·안내 행은 정상 처리된다. 각 행은 `try/except`로 감싸 예기치 못한 예외도 `INVALID_INPUT(INTERNAL_ERROR)`로 바꾸고 다음 행을 계속 처리한다(테스트에서는 이 경로가 0건이어야 함).

**구매일을 다른 기준일로 대입하지 않는다.** 개봉일·조리일 기준이 필요한 품목(현재 들기름)은 기준표 안내로 처리되며, 엔진은 구매일을 개봉일로 쓰는 경로를 갖지 않는다.

### 5.4 날짜 계산 (`dates.py`)
기존 `StorageRuleService.period_dates`를 순수 함수로 이식한다.
- `Days`: +n일, `Weeks`: +7n일
- `Months`: 달 이동 후 `min(원래 일, 그 달 말일)` / `Years`: 12n개월로 같은 규칙
- 예: 2026-01-31 + 1개월 = **2026-02-28**, 2024-01-31 + 1개월 = 2024-02-29, 2024-02-29 + 1년 = 2025-02-28
- 권장 날짜 = `durationMin` 적용일 (`selectionPolicy=MINIMUM_OF_PUBLISHED_RANGE`), 범위 끝 = `durationMax` 적용일

### 5.5 날짜 파싱
`YYYY-MM-DD` 엄격 형식만 허용(`date.fromisoformat` + 정규식 `^\d{4}-\d{2}-\d{2}$`). `2026-2-30`, `2026/12/01`, 빈 문자열(→ None으로 취급하지 않고 INVALID)은 해당 행 `INVALID_INPUT`. UI는 date picker를 쓰므로 형식 오류는 주로 CLI·평가 입력에서 발생한다.

---

## 6. 인터페이스

### 6.1 Python API
```python
from mealfit_expiry import load_ruleset, predict_receipt, ReceiptInput, ItemInput

ruleset = load_ruleset()   # 기본: 패키지 내 v2 기준표 + aliases-v1, SHA·버전 검증
results = predict_receipt(ReceiptInput(purchase_date="2026-12-01", items=[ItemInput("유정란 10구", ...)]),
                          ruleset=ruleset)   # -> list[ItemResult], 입력 순서 보존, len 동일
```
`load_ruleset(rules_path=None, aliases_path=None)`로 새 기준표 버전을 주입할 수 있다(가이드라인 변경 시 재평가용).

### 6.2 CLI
```powershell
python -m mealfit_expiry predict --input examples/receipt.json --output out.json
python -m mealfit_expiry coverage          # 59종 처리 현황(날짜 50 / 안내 9) 출력
```
입력 JSON은 `ReceiptInput`과 동일한 스키마(snake_case).

### 6.3 Streamlit (`app/streamlit_app.py`)
실행: `streamlit run app/streamlit_app.py`

화면 흐름(PRD ①~④):
1. **입력 영역**: 영수증 텍스트(textarea, 품목당 한 줄), 공통 구매일(date_input + "미확인" 체크).
2. **품목별 조건 표**(`st.data_editor` 또는 행별 expander): 원문 / 보관 장소(냉장·냉동·실온·모름) / 조건 확인 체크(선택한 장소의 규칙 `stateLabel`·`conditions`를 툴팁·캡션으로 표시) / 구매 직후 보관 여부 / 보관 시작일 / 표시 기한 + 종류 / 표준명 수정(59종 selectbox, 기본 "자동").
3. **‘예측하기’**: `predict_receipt()` 호출. 결과 표 컬럼: 원문 · 자동 표준명 · 적용 표준명 · 수정 여부 · 상태 · 날짜 또는 안내 · 근거(규칙 ID, 범위·단위, 기준일, 출처, 기준표 버전).
4. **수정 후 재계산**: 사용자가 이름·조건을 바꾼 뒤 다시 예측.

구현 메모(2일 차 오전): 품목별 입력은 `st.data_editor` 대신 행마다 selectbox·date_input을 둔다. 날짜 칸을 비워 둘 수 있고, `AppTest`로 위젯 값을 넣어 패리티를 검증할 수 있어서다. 위젯 키는 `행 번호 + 원문 해시`라 원문이 바뀐 행은 입력이 초기화된다. 보관 장소를 고르면 `engine.describe_rule()`로 규칙 조건을 미리 보여준다(표시용, 판정에는 쓰지 않음). 기준일(`as_of`)은 앱이 오늘 날짜로 넘기고, 테스트는 세션 상태로 고정한다.

상태 관리(`st.session_state`):
| 키 | 의미 |
|---|---|
| `receipt_signature` | 원문 텍스트+구매일 해시. 바뀌면 자동 판정 스냅샷 초기화 |
| `auto_results` | 해당 영수증의 **첫 자동 판정**(override 제거 입력으로 계산). 재계산해도 유지 |
| `latest_results` / `latest_inputs_hash` | 마지막 예측 결과와 그때의 입력 해시 |
| `inputs_dirty` | 현재 입력 해시 ≠ `latest_inputs_hash` → 결과 표 위에 "입력이 바뀌었습니다. 아래는 직전 결과입니다" 경고 |

표시 규칙:
- 자동 판정 열과 현재(수정 후) 결과 열을 나란히 보여준다. `is_user_override=True` 행에는 **‘사용자 수정’** 배지.
- `RECOMMENDED_DATE` 행에는 고지문 고정 표시: "식재료와 보관 조건을 기준으로 산정한 권장 보관 날짜입니다. 실제 제품의 소비기한이나 식품의 안전성을 보장하지 않습니다." (기존 `DISCLAIMER` 재사용)
- `LABEL_DATE` 행은 "제품 표시(소비기한/유통기한/…)"로 표기하고 "권장 보관 날짜"라는 말을 쓰지 않는다.

---

## 7. 상태·사유 코드

### 7.1 상태별 화면 문구 기본값
| status | 날짜 | 화면 표기 |
|---|---|---|
| LABEL_DATE | 표시 기한 | `2026-12-18 (제품 표시)` |
| RECOMMENDED_DATE | min_date | `2026-12-22 (권장 · 21~35일 · 기준일 2026-12-01)` |
| GUIDANCE_ONLY | 없음 | 기준표 `guidance.message` |
| NEEDS_INGREDIENT | 없음 | `재료 확인 필요` |
| NEEDS_INPUT | 없음 | 요청 필드별 문구 (보관 장소를 선택해 주세요 / 조건을 확인해 주세요 / 구매일을 입력해 주세요 / 보관 시작일을 입력해 주세요) |
| NO_RULE_FOR_CONDITION | 없음 | `해당 조건 기준 없음` + `guidance.message` |
| INVALID_INPUT | 없음 | `입력 수정 필요: <필드>` |

### 7.2 reason_code
`LABEL_DATE_PROVIDED`, `LABEL_DATE_INVALID`, `INGREDIENT_UNMATCHED`, `INGREDIENT_AMBIGUOUS`, `OVERRIDE_INVALID`, `PRODUCT_LABEL` · `NO_FIXED_PERIOD` · `CONDITION_SPECIFIC` · `OPENING_DATE_REQUIRED`(기준표 guidance.type 그대로), `STORAGE_LOCATION_REQUIRED`, `NO_RULE_FOR_LOCATION`, `CONDITION_CONFIRMATION_REQUIRED`, `CONDITION_NOT_MET`, `PURCHASE_DATE_REQUIRED`, `PURCHASE_DATE_INVALID`, `ANCHOR_DATE_REQUIRED`, `ANCHOR_DATE_INVALID`, `ANCHOR_DATE_IN_FUTURE`, `ANCHOR_BEFORE_PURCHASE`, `ANCHOR_CONFLICT`(구매 직후 보관인데 다른 보관 시작일), `PURCHASE_DATE_IN_FUTURE`, `RULE_APPLIED`, `INTERNAL_ERROR`, 입력값 형식 오류: `RAW_TEXT_INVALID`, `STORAGE_LOCATION_INVALID`, `LABEL_DATE_KIND_INVALID`, `CONDITION_CONFIRMED_INVALID`, `STORAGE_STARTED_ON_PURCHASE_INVALID`

평가의 "안내 사유 일치"는 `reason_code`로 채점한다.

---

## 8. 인수 사례 → 테스트 명세 (`tests/test_acceptance.py`)

공통: `reference_version == "storage-rules-20261202-v2"`.

| # | 입력 | 기대 결과 |
|---|---|---|
| AC1 | `유정란 10구`, 구매일 2026-12-01, FRIDGE, condition_confirmed=True, storage_started_on_purchase=True | auto=달걀(ALIAS), RECOMMENDED_DATE, date=**2026-12-22**, rule=`refrigerated-raw-13`, 21~35 Days, max_date=2027-01-05, anchor=2026-12-01(PURCHASE_DATE) |
| AC2 | AC1 + label_date=2026-12-18 | LABEL_DATE, date=**2026-12-18**, date_source=PRODUCT_LABEL, auto=달걀, rule=None (계산값으로 덮어쓰지 않음) |
| AC3 | `우유 1L`, FRIDGE, 표시 기한 없음 | auto=우유, GUIDANCE_ONLY, reason=PRODUCT_LABEL, date=None, 메시지에 제품 표시 기한 확인 안내 |
| AC4 | `들기름`, 구매일 있음, 개봉일 미확인 | auto=들기름, GUIDANCE_ONLY, reason=OPENING_DATE_REQUIRED, date=None (구매일을 개봉일로 대입하지 않음) |
| AC5a | `달걀`, UNKNOWN | NEEDS_INPUT, missing=[storage_location], date=None |
| AC5b | `달걀`, FREEZER | NO_RULE_FOR_CONDITION, reason=NO_RULE_FOR_LOCATION, date=None |
| AC6 | [`미등록 상품 A`, `우유`] → 이후 1행 override=13(달걀) | 1차: [NEEDS_INGREDIENT, GUIDANCE_ONLY]. 수정 후: 1행 auto_ingredient=None 유지, applied=달걀, is_user_override=True(조건 미입력이므로 NEEDS_INPUT), 2행 변화 없음. UI 테스트에서 `auto_results` 스냅샷 불변 확인 |
| AC7 | `통감자`, 구매일 2026-01-31, PANTRY, condition_confirmed=True, storage_started_on_purchase=True (`통감자→감자` 별칭 승인 전제, 11장 Q1) | auto=감자(ALIAS), RECOMMENDED_DATE, rule=`foodkeeper-297-4-pantry`, date=**2026-02-28**, 1~2 Months, max_date=2026-03-31 |

추가 단위 테스트:
- `test_dates.py`: 말일·윤년·주 단위·년 단위 경계, 범위 min≤max.
- `test_normalize.py` / `test_matcher.py`: 5.1 표 전체, 가공식품 비연결(딸기우유·토마토케첩·훈제연어), 별칭 충돌 시 로드 실패.
- `test_engine.py`: 행 격리(1행 INVALID여도 2행 정상), 잘못된 구매일이 안내 행에 영향 없음, 결정성(같은 입력 2회 → `to_dict()` 동일), 출력 길이·순서 보존.
- `test_ruleset.py`: SHA-256·버전 일치, 59종, (재료, 장소) 유일성, GUIDANCE_ONLY ⇔ rules 비어 있음, 9종 안내 목록 고정.
- `test_streamlit_parity.py`: `streamlit.testing.v1.AppTest`로 AC1~AC7 입력을 화면에 넣고 예측 → 세션에 저장된 결과의 `to_dict()`가 `predict_receipt()` 결과와 동일한지 비교.

---

## 9. 평가 설계 (`eval/`)

### 9.1 데이터 포맷 (JSONL, 품목 1행)
```json
{"receipt_id": "R-0007", "split": "test", "origin": "real",
 "purchase_date": "2026-12-01", "line_no": 1, "raw_text": "유정란 10구",
 "input": {"storage_location": "FRIDGE", "condition_confirmed": true, "storage_started_on_purchase": true,
           "label_date": null, "label_date_kind": "UNKNOWN"},
 "gold": {"ingredient_id": 13, "status": "RECOMMENDED_DATE", "date": "2026-12-22", "reason_code": "RULE_APPLIED",
          "date_allowed": true, "rule_source": "refrigerated-raw-13"},
 "reference_version": "storage-rules-20261202-v2"}
```
- 조사 노트 권고에 따라 정답 행에 식품 상태·표시 종류와 날짜·보관 장소·기준일·적용 규칙과 출처를 기록한다.
- `gold.ingredient_id`가 null이면 "표준명 없음"(재료 인식률 분모에서 제외).
- `gold.date_allowed=false`: 날짜를 내면 안 되는 품목(안내·확인 필요·조건 없음).

### 9.2 분리 원칙
- **영수증 단위 분리**: 같은 `receipt_id`가 dev와 test에 동시에 존재하면 `evaluate.py`가 실패한다.
- test 데이터는 별칭·정규화 튜닝에 사용하지 않는다(실패 사례를 보고 별칭을 추가하면 다음 버전 평가로 기록).
- `origin`이 `real` / `synthetic`인 데이터는 **따로 집계**한다.

### 9.3 지표 (자동 판정만 채점 — `override_ingredient_id`는 채점 시 제거)
| 지표 | 정의 |
|---|---|
| 재료명 자동 인식률 | (gold 표준명이 있는 품목 중 `auto_ingredient.id == gold.ingredient_id`) ÷ (gold 표준명이 있는 전체 품목). NEEDS_INGREDIENT로 남은 정답 품목도 분모 포함 |
| 최종 결과 일치율 | (전체 품목 중 표준명(해당 시)·`status`·`date` 또는 `reason_code`가 모두 일치) ÷ 전체 품목 |
| 날짜 금지 위반 수 | `gold.date_allowed=false`인데 모델이 `date`를 낸 건수 (별도 보고, 목표 0) |
| 보조: 표시값 전사 정확도 | LABEL_DATE 행의 날짜·종류 일치 (조사 노트 권고, 보관 가이드 적용 일치율과 분리) |

### 9.4 리포트 (`eval/reports/<date>-<referenceVersion>.md` + `.json`)
- 실행 명령, 커밋 해시, 기준표 버전, 별칭 버전
- split × origin별 표본 수(영수증 수/품목 수), 적중 건수, 비율
- 날짜 금지 위반 수
- 실패 사례 표: 원문 / gold / 예측 / 차이 유형(식별·상태·날짜·사유)
- **실제 평가 자료가 없으면 "합성 결과"로 명시하고 실제 성능은 "미측정"으로 기재**

> 이 지표는 기준표 적용의 정확도이며 식품이 실제로 변질되는 시점을 맞힌 비율이 아니다(리포트 머리말에 명시).

비율에는 95% Wilson 신뢰구간을 함께 적는다. 표본이 작아 구간이 겹치는 차이는 우열로 해석하지 않는다.

### 9.5 비교 실험 (`eval/systems.py`)
같은 평가셋으로 아래 시스템을 함께 채점한다. 판정 로직은 같게 두고 식별만 바꾼 변형 두 개로 식별 방식의 영향을 떼어 보고, 기존 코드 경로와는 파이프라인 전체를 비교한다.

| 시스템 | 구성 |
|---|---|
| `mealfit` | 본 모델 (표준명·검증 별칭 완전 일치) |
| `mealfit-substring` | 식별만 최장 부분 포함으로 교체 |
| `mealfit-fuzzy` | 식별만 문자열 유사도(difflib ≥ 0.6) 최근접으로 교체 |
| `legacy-stockin` | 기존 `MEALFIT_DL_LLM` 코드(바이트 그대로 보관): 라벨 재료명 추출기 + `StorageRuleService.preview_stock_in` |

추가로 **오식별 위험 점검**을 한다. 정답이 '재료 확인 필요'인 품목에 사용자가 조건 확인을 모두 체크했다고 가정하고 날짜가 나오는지 센다. 결과 해석은 `docs/EVALUATION.md`에 정리한다.

---

## 10. 비기능 요구사항

| 항목 | 기준 |
|---|---|
| 런타임 | Python 3.12, 외부 네트워크·모델 다운로드 없음 |
| 의존성 | 코어: 표준 라이브러리만. 앱: `streamlit`. 테스트: `pytest` |
| 성능 | 영수증 100행 판정 < 100ms (기준표는 프로세스당 1회 로드, Streamlit은 `st.cache_resource`) |
| 결정성 | 코어에서 `date.today()` 호출 금지(테스트로 grep 검사), 결과 직렬화 순서 고정 |
| 무결성 | 기준표 SHA-256·버전 불일치 시 로드 실패(조용히 다른 버전을 쓰지 않음) |
| 개인정보 | 영수증 원문은 로컬 처리만, 로그에 원문 미기록. 평가용 실제 영수증은 매장명·카드번호 등 제거 후 저장 |

---

## 11. 미결 사항 (기획자 확인 필요)

| # | 질문 | 임시 설계 |
|---|---|---|
| Q1 | AC7 원문 `통감자`는 v2 표준명(감자)·기존 별칭 어디에도 없음. `통감자 → 감자`를 검증된 별칭으로 등록해도 되는가? | 등록 전제로 `aliases-v1`에 포함 요청(규칙 `stateLabel`도 "통감자"라 의미 일치). 미승인 시 AC7은 `감자` 원문으로 검증 |
| Q2 | 영수증 대표 품목 표기(유정란 외)와 별칭 승인 범위 | 1일 차 오전 전달 목록을 `aliases-v1`으로 확정, 이후 추가는 v2로 버전업 |
| Q3 | 표시 날짜 종류를 모를 때(조사 노트: "포장의 날짜 종류 확인") 날짜를 표시할지 | PRD AC2를 따라 날짜는 LABEL_DATE로 표시하고 "종류 확인" 문구를 부가. 종류 미확인 시 날짜를 비우길 원하면 정책 변경 |
| Q4 | 유통기한(SELL_BY)만 있는 우유 등에 대해 모델이 추가 일수를 더하지 않는 것 확인 | 더하지 않음(조사 노트 일치). 표시 그대로 "유통기한 2026-12-18" |
| Q5 | 구매일 미확인 + 구매 직후 보관인 행 | NEEDS_INPUT(구매일). 오늘 날짜로 대체하지 않음 |
| Q6 | 평가용 실제 영수증 확보 여부와 건수 | 없으면 합성 데이터로 결과 작성, 실제 성능 미측정 표기 |
| Q7 | 같은 보관 장소에 여러 상태 규칙이 생기는 차기 기준표 시점 | 현재는 확인 체크 방식, 발생 시 `food_state` 입력 추가 |

---

## 12. 스프린트 작업 계획 (개발자)

| 시점 | 작업 | 완료 조건 |
|---|---|---|
| 1일 차 오전 (기획 자료 대기 중 병행) | 저장소 골격·`pyproject.toml`, 기준표 바이트 반입 + `ASSETS.md`(커밋·SHA), `rules.py` 로더·검증, `dates.py` 이식 + 테스트 | `test_ruleset`, `test_dates` 통과 |
| 1일 차 오후 | `normalize.py`, `matcher.py`, `aliases-v1.json`(기획 전달분 반영), `engine.py` 판정 파이프라인, CLI | AC1~AC7 함수 테스트 통과. 날짜·안내·확인 필요 사례 실행 결과(JSON)를 기획자에게 전달 |
| 2일 차 오전 | Streamlit 입력·결과 화면, 수동 수정·재계산·직전 결과 표시, 패리티 테스트 | `test_streamlit_parity` 통과 |
| 2일 차 오후 | `eval/evaluate.py`, dev/test/synthetic 데이터 정리, 성능표·실패 사례 리포트, README 실행 가이드. 기획자 인수 재현 지원 | 리포트 생성, 기획자 7건 재현 |

### 12.1 개발 완료 기준 (PRD)
- [x] 인수 사례 7건 모두 통과 (함수·화면 양쪽) — 유정란·통감자는 승인 전 별칭에 의존
- [x] 같은 입력에 대해 모델 함수와 화면이 동일한 결과
- [x] 인도물: 실행 명령, 기준표 버전, 평가 건수·적중 건수, 실패 사례 → [HANDOFF.md](HANDOFF.md)
- [x] 실제 평가 자료가 없으면 합성 결과로 표기, 실제 성능 "미측정"

### 12.2 가이드라인 변경 시
기획자가 변경된 조건·근거·기대 결과를 문서로 전달 → 새 기준표 JSON을 `data/`에 추가하고 SHA·버전 고정 → `load_ruleset(rules_path=...)`로 전체 평가 재실행 → 버전별 리포트를 나란히 보관.

---

## 13. PRD 추적 매트릭스

| PRD 요구사항 | 설계 위치 | 검증 |
|---|---|---|
| 여러 품목 입력, 입력 순서대로 한 행씩 반환 | 5.3 `predict_receipt`, 4.4 | test_engine(순서·길이) |
| 이름 정규화, 숫자·단위 제거 후 가공식품 의미 보존 | 5.1 | test_normalize |
| 표준명/검증 별칭 단일 일치 시에만 자동 연결 | 5.2, 4.2 | test_matcher, AC1·AC6 |
| 표시 기한 우선, 잘못된 날짜는 행 수정 요청 | 5.3 [1], 5.5 | AC2, test_engine |
| 안내 품목은 기준표 사유 표시 | 5.3 [3] | AC3·AC4 |
| 보관 장소·상태 확인, 미입력 요청, 조건 없으면 "해당 조건 기준 없음" | 5.3 [3] | AC5a·AC5b |
| 구매 직후 보관이면 구매일 사용, 다른 시점은 별도 확인 | 5.3 [4] | AC1·AC4, test_engine |
| 최소 기간 적용 + 전체 범위 표시, 월·년 달력·말일 | 5.4 | AC7, test_dates |
| 날짜 불가 행은 안내만, 다른 품목 계속 처리 | 2-3, 5.3 | test_engine(행 격리) |
| 출력: 원문·자동/적용 표준명·수정 여부·상태·날짜/안내·근거·버전 | 4.4 | 스키마 테스트 |
| 같은 입력·같은 버전 → 같은 결과, Streamlit 없이 호출 | 2-1, 6.1·6.2 | test_engine(결정성) |
| Streamlit 한 화면 흐름, 자동/수정 결과 구분, 직전 결과 표시 | 6.3 | test_streamlit_parity, 수동 검수 |
| 평가: 영수증 단위 분리, 실제/합성 별도, 두 지표 + 날짜 금지 위반 | 9장 | evaluate.py |

---

## 부록 A. 재사용 자산 출처
- 보관 정책: `MEALFIT_DL_LLM/docs/expiry-prediction.md` @ `fc170d7`
- 기준표: `MEALFIT_DL_LLM/ai-service/mealfit_ai/services/storage_rules.json` @ `fc170d7` (139,800 bytes, SHA-256 `4aa078b7…b838f`, 상세는 `ASSETS.md`)
- 날짜 계산: `storage_rule_service.py`의 `period_dates`, `rule_conditions`, `DISCLAIMER` — `ServiceError`/Flask 의존을 제거해 순수 함수로 이식
- 재료명 추출: `label_ingredient_service.py`의 `_ORIGIN_PREFIX`, `_EXTENDED_ALIASES` — 59종 대상 별칭만 선별해 `aliases-v1.json` 초안으로 사용. 기존 서비스의 "앞에 브랜드가 붙어도 허용"(glued) 매칭은 PRD의 "검증된 별칭 일치" 원칙과 충돌하므로 **자동 연결에는 쓰지 않음**

## 부록 B. 기존 `StorageRuleService.predict`와의 차이
| 항목 | 기존 서비스 | 본 설계 |
|---|---|---|
| 재료 입력 | `ingredientId` + 정확한 `ingredientName` | 영수증 원문 → 정규화·별칭 매칭 |
| 상태·온도 | `foodState`, `storageTemperatureC`, 연속 보관 플래그 등 개별 필드 | 규칙 조건 일괄 확인(`condition_confirmed`) + 구매 직후 보관 여부 |
| 표시 기한 | `hasUserExpiry=True`면 안내만 반환 | 표시 날짜를 결과 날짜로 표시(LABEL_DATE) |
| 오류 처리 | 422 예외(요청 단위) | 행 단위 INVALID_INPUT, 다른 행 계속 |
| `as_of` | 필수 | 선택(미래 검증용), 코어는 today 미사용 |
