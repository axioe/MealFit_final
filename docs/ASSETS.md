# 재사용 자산 출처

출처 저장소: [`axioe/MEALFIT_DL_LLM`](https://github.com/axioe/MEALFIT_DL_LLM) @ `fc170d7eec0a707925de64eee811efd04c26c32a`

## 1. 기준표 `storage-rules-20261202-v2`

| 항목 | 값 |
|---|---|
| 원본 경로 | `ai-service/mealfit_ai/services/storage_rules.json` |
| 반입 경로 | `src/mealfit_expiry/data/storage-rules-20261202-v2.json` |
| 크기 | 139,800 bytes (UTF-8, BOM 없음, LF) |
| git blob SHA-1 | `a1fd56fc1925e13c194e319e40642f1146d50e28` (원본 커밋 tree 항목과 일치 확인) |
| SHA-256 | `4aa078b7bcfb2ebce1d5b06d073cd09d7aa6377518c3299a944254970efb838f` |
| 내용 변경 | 없음 (바이트 그대로) |
| 검증 위치 | `src/mealfit_expiry/rules.py`의 `PINNED_TABLES`, `tests/test_ruleset.py` |

반입 명령(재현용):

```bash
C=fc170d7eec0a707925de64eee811efd04c26c32a
P=ai-service/mealfit_ai/services/storage_rules.json
gh api "repos/axioe/MEALFIT_DL_LLM/contents/$P?ref=$C" -H "Accept: application/vnd.github.raw" \
  > src/mealfit_expiry/data/storage-rules-20261202-v2.json
git hash-object src/mealfit_expiry/data/storage-rules-20261202-v2.json   # a1fd56fc… 이어야 함
```

> PowerShell의 `>` 리다이렉트는 UTF-8 BOM과 CRLF를 붙여 바이트가 바뀐다. Git Bash로 받거나 `git show`를 쓴다.
> `.gitattributes`에서 `src/mealfit_expiry/data/**`의 줄바꿈 변환을 끄므로 Windows에서 체크아웃해도 SHA가 유지된다.

## 2. 날짜 계산 — `storage_rule_service.py`

| 원본 | 이식 위치 | 변경 |
|---|---|---|
| `StorageRuleService.period_dates(rule, stocked)` | `mealfit_expiry.dates.add_duration` / `period_dates` | 규칙 dict 대신 (기준일, 최소, 최대, 단위)를 받는 순수 함수로 분리. 계산 방식(일·7일 주·달력 월/년·말일 보정)은 동일. 알 수 없는 단위·음수 기간은 예외 |
| `StorageRuleService.__init__` 기준표 검증 | `mealfit_expiry.rules.parse_rule_table` | 59종·기간·단위·출처 검사에 더해 버전/SHA 고정, (재료, 보관 장소) 유일성, GUIDANCE_ONLY ⇔ 규칙 없음, counts 일치, 엔진 미지원 값(개봉 후 규칙, 다른 기준 시점·선택 정책) 거부를 추가 |
| `DISCLAIMER`, `rule_conditions` | (1일 차 오후 엔진에서 이식 예정) | — |

## 3. 재료명 추출 — `label_ingredient_service.py`

1일 차 오후 `normalize.py`·`aliases-v1.json` 작업에서 `_ORIGIN_PREFIX`와 59종 대상 별칭만 선별해 사용 예정(SDD 4.2·부록 A).

## 4. 영수증 OCR 엔진·모델 (반입하지 않음, 설치 시 내려받음)

| 항목 | 값 |
|---|---|
| 엔진 | `paddleocr==3.3.2`, `paddlepaddle==3.2.2` — 기존 `MEALFIT_DL_LLM` `ai-service/requirements-ocr.txt`와 같은 버전 |
| 모델 | `PP-OCRv3_mobile_det` + `korean_PP-OCRv5_mobile_rec`(기본). `korean_PP-OCRv3_mobile_rec`도 선택 가능 — 기존 `label_ocr_worker.py`의 기본 모델은 v3 인식 모델 |
| 출처 | PaddleOCR 공식 모델 저장소 (`python -m mealfit_expiry ocr-setup`이 PaddleX를 통해 내려받음) |
| 저장소 반입 | 하지 않음. 코드는 기존 서비스 코드를 복사하지 않고 새로 작성했다(행 묶기·품목 구간 규칙은 기존 `receipt_parser.py`의 키워드 목록을 줄여 참고) |

