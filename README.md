<div align="center">

<img src="assets/readme-banner.svg" alt="MealFit 밀핏 - 영수증 한 장으로 두 가지 날짜" width="100%">

영수증 한 장으로 식재료의 <b>권장 보관 날짜</b>와 <b>소진·재구매 시점</b>을 함께 알려 주는<br>
<b>규칙 기반 예측 모델</b> 두 개와, 사진을 읽는 <b>딥러닝 OCR 앞단</b>, 둘을 한 화면에 잇는 <b>Streamlit 시연</b>

**🔗 시연 앱: [mealfitfinal1215.streamlit.app](https://mealfitfinal1215.streamlit.app/)**

![Python](https://img.shields.io/badge/Python-3.12-123F34?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-시연_화면-4E7A45?style=for-the-badge)
![PaddleOCR](https://img.shields.io/badge/PaddleOCR-PP--OCRv5-555555?style=for-the-badge)

[🏆 핵심 성과](#results) · [🧩 핵심 기능](#features) · [🧪 사용 모델과 실험](#selection) · [🛠 기술 스택](#stack) · [👥 팀 구성](#team) · [🔁 작업 흐름](#pipeline) · [🚀 로컬 실행](#run)

</div>

<br>

> 권장 보관 날짜는 식재료와 보관 조건을 기준으로 산정한 값입니다. 실제 제품의 소비기한이나 식품의 안전성을 보장하지 않습니다.
> 아래 수치는 모두 **합성·가상 데이터** 결과이며, 실제 영수증·실제 사용자에 대한 성능은 측정하지 않았습니다.
> 설계·검증 보고서 같은 문서는 GitHub에 두지 않고 **팀 Google Drive 문서 폴더**에서 관리합니다. 이 저장소에는 코드와 데이터만 있습니다.

<br>

<a name="results"></a>
<h2 align="center">🏆 핵심 성과</h2>

<p align="center">
  <img src="assets/readme-results.png" alt="핵심 성과: 권장 보관 날짜 평가 최종 일치 92.2%, OCR 흐린 사진 90.2%, 재구매 가상 사례 10/10 통과, 머신러닝 대비 오차 -7.2%p이지만 정답 데이터가 모자라 규칙 유지" width="100%">
</p>

<details>
<summary><b>측정 조건과 설명 보기</b></summary>

<br>

| 영역 | 결과 | 비교한 대안 |
|---|---|---|
| 권장 보관 날짜 | 평가용 합성 영수증 51건 **최종 일치 92.2%**, 날짜를 내면 안 되는 품목에 날짜를 낸 건수 **0** | 부분 포함·유사도 식별 90.2%, 기존 코드 경로 72.5%(금지 위반 3건) |
| 영수증 OCR | 흐린 사진 최종 일치 **70.6% → 90.2%**(PP-OCRv3 → PP-OCRv5), 90° 회전 사진 **0% → 89.5%**(방향 분류기) | 4방향 모두 읽기는 정확도가 같지만 4배 느려 탈락 |
| 재구매 예측 | 가상 사례 **10/10 통과**, 권장일 안전 여유 40%로 권장일 전 소진 **30~33% → 5~8%** | 최근 평균·지수 가중·Croston·중앙값·Gradient Boosting 등 29개 설정 |
| 연동 | 두 모델을 **수정하지 않고** 결과 날짜만 비교, 소진이 보관 기한보다 늦으면 알림 | - |

- **보관 모델**: 영수증 단위로 개발용 10장(53건)과 평가용 10장(51건)을 나눠, 설정은 개발용으로만 고르고 평가용은 마지막에 채점했다. 정답 날짜는 기준표를 보고 손으로 적었다. 인수 사례 7건은 모두 통과한다.
- **OCR**: 합성 영수증 이미지(깨끗한 것·흐린 사진 처리한 것)로 평가했다. v5는 v3보다 약 2배 느리다(영수증당 2.4~2.6초 대 1.3초). 두 모델 모두 다른 재료로 잘못 연결하거나 금지 날짜를 낸 건수는 0이다.
- **재구매**: 가구 800곳·구매 21,324건의 가상 백테스트다. 개발용 400곳으로 튜닝하고 평가용 400곳에서 한 번 채점했다. 머신러닝(Gradient Boosting)은 오차율을 36.9%에서 29.7%로 낮췄지만 정답이 있는 구매 약 1,300건 이상이 필요해 지금은 규칙 모델을 유지한다.
- 절대 수치보다 **방법 사이의 순위와 틀리는 방식**을 근거로 삼는다.

</details>

<br>

<a name="features"></a>
<h2 align="center">🧩 핵심 기능</h2>

<p align="center">
  <img src="assets/readme-features.png" alt="핵심 기능 6가지: 권장 보관 날짜, 영수증 사진 OCR, 소진일·재구매일 예측, 두 모델 연동, 모델 비교·튜닝 실험, Streamlit 시연 앱" width="100%">
</p>

<details>
<summary><b>기능별 상세 설명 보기</b></summary>

<br>

| 기능 | 한 줄 설명 | 코드 |
|---|---|---|
| 권장 보관 날짜 | 영수증 품목과 보관 조건으로 기준표 59종(날짜 50종·안내 9종)을 적용 | `src/mealfit_expiry/` |
| 영수증 사진 OCR | 사진을 읽어 품목 줄과 구매일 후보를 입력란에 채움 (딥러닝은 읽기만) | `src/mealfit_expiry/ocr.py` |
| 소진일·재구매일 예측 | 개인 사용 이력과 재고로 예상 소진일, 안전 여유를 둔 권장 재구매일 계산 | `repurchase/` |
| 두 모델 연동 화면 | 한 화면에서 소진일과 권장 보관 날짜를 나란히 비교 | `linkage/`, `app.py` |

#### 1. 권장 보관 날짜
- 표시 기한이 있으면 그대로 쓰고, 없으면 표준 재료를 **완전 일치**로만 연결해 보관 장소·조건을 확인한 뒤 최소 기간을 날짜로 계산한다.
- 후보가 없거나 여러 개면 '재료 확인 필요'로 남긴다. 느슨하게 연결하면 훈제연어가 연어로, 토마토 주스가 토마토로 이어져 엉뚱한 날짜가 나가기 때문이다.
- 같은 입력과 같은 기준표(`storage-rules-20261202-v2`)에는 항상 같은 결과가 나온다.

#### 2. 영수증 사진 OCR
- 읽기 전에 문서 방향 분류기(`PP-LCNet_x1_0_doc_ori`)로 돌아간 사진을 세우고, 글자 영역 검출(`PP-OCRv3_mobile_det`)과 한국어 인식(`korean_PP-OCRv5_mobile_rec`, 기본값)으로 읽는다.
- 판정은 텍스트 입력과 같은 규칙 모델이 하므로, OCR이 틀려도 엉뚱한 재료가 아니라 확인 요청이 된다. 사진은 저장하지 않는다.

#### 3. 소진일·재구매일 예측
- 근거 우선순위는 일별 사용 기록, 확인된 소진 기간, 직접 입력, 같은 수량의 구매 간격 순이다.
- 예상 소진일은 `구매일 + 올림(재고 ÷ 하루 사용량)`, 권장 재구매일은 `소진일 - 미리 장볼 일수 - 안전 여유`(소진까지 일수의 40%, 내림)이다. 근거가 없으면 날짜를 비우고 사유를 표시한다.

#### 4. 두 모델 연동 화면
- 두 모델은 서로를 모르고, `linkage/`가 두 결과 날짜만 받아 비교한다. 표준명이 정확히 같을 때만 연결하며(설탕은 보관 모델에 없어 연결하지 않음), 보관 장소는 사용자가 고른다.
- 소진일이 보관 날짜보다 늦으면 '소진 전에 보관 기간이 지날 수 있음'을 알리고 권장 재구매일은 바꾸지 않는다.

</details>

<br>

<a name="selection"></a>
<h2 align="center">🧪 사용 모델과 실험 결과</h2>

두 예측 모델은 **규칙 기반**이고 딥러닝은 OCR에만 씁니다. 후보를 비교해 이긴 설정만 운영 코드에 반영했습니다.

<p align="center">
  <img src="assets/readme-models.png" alt="영역별 사용 모델: 재료 식별 완전 일치, OCR 인식 korean_PP-OCRv5_mobile_rec, 회전 보정 PP-LCNet_x1_0_doc_ori, 검출 PP-OCRv3_mobile_det, 사용 속도 추정 전체 기록 평균, 권장 재구매일 안전 여유 40%" width="100%">
</p>

<details>
<summary><b>실험 결과 표 전체 보기</b> (식별기 · OCR · 재구매 비교·튜닝 · 재현 방법)</summary>

<br>

두 모델은 **규칙 기반**이고, 딥러닝은 영수증 사진을 읽는 OCR에만 씁니다. 머신러닝·통계 후보는 모두 *대안으로 실험해 비교*했으며, 비교에서 이긴 설정만 운영 코드에 반영했습니다. 공통 규칙은 같습니다. 설정은 **개발용 데이터로만** 고르고, 평가용은 마지막에 한 번만 채점하며, 일치율뿐 아니라 **틀리는 방식**도 함께 봅니다.

### 한눈에 보기

| 영역 | 담당 | 운영에 쓰는 모델 | 비교한 후보 | 결정 |
|---|---|---|---|---|
| 재료 식별 | 김영현 | 표준명 + 검증 별칭 32개 **완전 일치** | 별칭 없는 완전 일치, 부분 포함, 문자열 유사도, kNN, 로지스틱 회귀 | 완전 일치 유지 |
| OCR 인식 | 김영현 | `korean_PP-OCRv5_mobile_rec` | `korean_PP-OCRv3_mobile_rec` | v5 채택 |
| OCR 회전 보정 | 김영현 | `PP-LCNet_x1_0_doc_ori` 방향 분류기 | 보정 없음, 4방향 읽고 신뢰도 합·평균 | 방향 분류기 채택 |
| OCR 검출 | 김영현 | `PP-OCRv3_mobile_det` | 후처리 18설정 | 기본 설정 유지 |
| 사용 속도 추정 | 백가연 | 유효 기록 전체의 평균 사용량 | 최근 K일, 달력 N일, 지수 가중, Croston-SBA, 중앙값, 구매 간격, 잔량 차분, 보정계수, Gradient Boosting | 현재 규칙 유지 |
| 권장 재구매일 | 백가연 | 예상 소진일 - 선구매 1일 - 안전 여유(기간의 40%) | 고정 일수, 기간 비례, 사용량 변동 비례 | 기간의 40% 채택 |

### 1. 권장 보관 날짜 모델 (김영현)

- **모델**: `src/mealfit_expiry/`. 표시 기한 확인 → 재료 식별 → 조건 확인 → 날짜 계산 순의 규칙 엔진이다. 기준표 `storage-rules-20261202-v2`(표준 59종: 날짜 50종·안내 9종)와 검증 별칭 `aliases-v1`(32개)만 사용하며, 같은 입력에는 항상 같은 결과가 나온다.
- **평가**: 합성 영수증 20장·104건을 영수증 단위로 개발용 10장(53건)·평가용 10장(51건)으로 나눴고, 정답 날짜는 기준표를 보고 손으로 적었다. 인수 사례 7건은 모두 통과한다.

식별기 선택 실험(`python eval/model_selection.py`, scikit-learn 필요). 식별기만 바꾸고 판정 엔진은 같다.

| 후보 | 설정 | 개발 일치 | 평가 재료명 인식 | 평가 최종 일치 | 날짜 금지 위반 | 확인 필요 품목에 다른 재료 연결 |
|---|---|---|---|---|---|---|
| **exact (운영)** | 표준명 + 별칭 완전 일치 | 98.1% | 91.1% | **92.2%** (47/51) | 0 | 0/6 |
| exact-nolias | 별칭 없이 표준명만 | 77.4% | 66.7% | 70.6% (36/51) | 0 | 0/6 |
| substring | 가장 긴 표준명·별칭 부분 포함 | 92.5% | 97.8% | 90.2% (46/51) | 0 | 1/6 (개발 2/5) |
| fuzzy | difflib 유사도 ≥ 0.9 | 98.1% | 91.1% | 92.2% (47/51) | 0 | 0/6 |
| kNN | 글자 1~3-gram TF-IDF 코사인, θ 0.9, 학습 문자열 990개 | 98.1% | 93.3% | 94.1% (48/51) | 0 | 0/6 |
| 로지스틱 회귀 | 글자 1~3-gram TF-IDF, C 1.0, θ 0.8 | 26.4% | 17.8% | 27.5% (14/51) | 0 | 0/6 |

- **개발 일치율이 같은 후보가 셋**(exact·fuzzy 0.9·kNN)이라 평가 결과로 고르지 않고 규칙 기반 완전 일치를 유지했다. kNN은 평가용에서 1건(48 대 47) 더 맞혔지만 51건 표본에서는 구분되지 않는 차이다.
- 로지스틱 회귀는 임계값을 넘는 확률이 거의 나오지 않아 대부분 '재료 확인 필요'로 남았다(날짜 누락 23건). 학습 문자열이 표준명·별칭뿐이라 새 표기를 일반화하지 못했다.

비교 평가(`python eval/evaluate.py`)에서는 식별 방식 변형과 기존 코드 경로도 같은 영수증으로 채점한다.

| 시스템 | 평가 재료명 인식 | 평가 최종 일치 | 날짜 금지 위반 | 날짜 누락 |
|---|---|---|---|---|
| mealfit (운영) | 91.1% | **92.2%** | 0 | 1 |
| mealfit-substring | 97.8% | 90.2% | 0 | 0 |
| mealfit-fuzzy (유사도 ≥ 0.6) | 97.8% | 90.2% | 0 | 0 |
| legacy-stockin (기존 MEALFIT_DL_LLM 코드를 그대로 실행) | 82.2% | 72.5% | 3 | 4 |

느슨한 식별은 재료명 인식률은 높지만 훈제연어→연어, 토마토 주스→토마토처럼 엉뚱한 재료에 연결해, 조건 확인을 통과시키면 다른 재료의 날짜가 나간다.

### 2. 영수증 사진 OCR (김영현)

| 단계 | 사용 모델 | 크기 |
|---|---|---|
| 문서 방향 분류 | `PP-LCNet_x1_0_doc_ori` (0·90·180·270°) | 6.6MB |
| 글자 영역 검출 | `PP-OCRv3_mobile_det` | 2.6MB |
| 한국어 글자 인식 | `korean_PP-OCRv5_mobile_rec` (기본값) | 14MB |

PaddleOCR 3.3.2 · PaddlePaddle 3.2.2(CPU). 평가는 합성 영수증 이미지(평가용 10장·51건)이며 `python eval/ocr_eval.py`로 재현한다(PaddleOCR 필요).

**인식 모델 비교** (검출 모델과 후처리는 동일)

| 이미지 | 모델 | 문자 오류율 | 품목명 완전 일치 | 구매일 인식 | 최종 일치 | 영수증당 시간 |
|---|---|---|---|---|---|---|
| 깨끗한 이미지 | `korean_PP-OCRv3_mobile_rec` (9.7MB) | 4.4% | 84.3% | 10/10 | 86.3% (44/51) | 1.3초 |
| 깨끗한 이미지 | **`korean_PP-OCRv5_mobile_rec`** (14MB) | 2.5% | 96.1% | 10/10 | 88.2% (45/51) | 2.4초 |
| 흐린 사진 | `korean_PP-OCRv3_mobile_rec` | 12.9% | 74.0% | 4/10 | 70.6% (36/51) | 1.3초 |
| 흐린 사진 | **`korean_PP-OCRv5_mobile_rec`** | 0.5% | 96.1% | 10/10 | 90.2% (46/51) | 2.6초 |

v5는 글자 사전이 11,945자(v3는 3,688자)이고 쉼표·마침표·괄호를 읽는다. 대가는 약 2배 느린 속도다. 두 모델 모두 다른 재료로 오식별하거나 금지 날짜를 낸 건수는 0이다.

**회전 보정 비교** (`python eval/ocr_orientation.py`, 90·180·270° 회전, 개발 159건·평가 153건)

| 방식 | 개발 최종 일치 | 평가 최종 일치 | 평가 구매일 | 영수증당 시간 |
|---|---|---|---|---|
| 보정 없음 | 0.0% (0/159) | 0.0% (0/153) | 10/30 | 2.5초 |
| **문서 방향 분류기 (채택)** | 94.3% (150/159) | 89.5% (137/153) | 30/30 | 2.4초 |
| 4방향 읽고 신뢰도 합 비교 | 11.3% (18/159) | 탈락 | - | 10.2초 |
| 4방향 읽고 신뢰도 평균 비교 | 94.3% (150/159) | 88.2% (135/153) | 30/30 | 10.4초 |

**검출 설정 튜닝** (`python eval/ocr_tuning.py`): 긴 변 제한 960·1600·2400 × 상자 점수 하한 0.5·0.6·0.7 × 영역 확장 1.5·2.0, 18설정이 모두 개발용 흐린 사진 51/53(96.2%), 오식별 0, 구매일 9/9로 같아 기본 설정을 유지했다.

### 3. 소진일·재구매일 예측 모델 (백가연)

- **모델**: `repurchase/model.py`. 개인 사용 이력과 현재 재고로 날짜를 계산하는 규칙 모델이며, 학습 데이터가 필요 없다.
  1. **근거 우선순위**: 일별 사용 기록 → 확인된 소진 기간 → 직접 입력한 한 팩 사용 일수 → 같은 수량의 구매 간격(3회 이상, 중앙값). 근거가 없으면 날짜를 비우고 사유를 표시한다.
  2. **예상 소진일** = 구매일 + 올림(재고 ÷ 하루 사용량), 하루 사용량 = 유효 관측 기간의 총사용량 ÷ 관측 일수.
  3. **권장 재구매일** = 예상 소진일 - 미리 장볼 일수(1일) - 안전 여유. 안전 여유 = 내림(소진까지 일수 × 0.4)이며 `--safety-ratio 0`으로 끌 수 있다.
- **검증**: 가상 사용 이력 181행의 10사례(달걀 6·간장 2·설탕 2)가 `verify_repurchase.py`에서 10/10 통과한다. 실제 사용자의 예측 오차는 아직 측정하지 않았다.

비교·튜닝 실험(`python -m experiments.repurchase.run`, 약 1분 반 소요): 실제 소진일을 아는 가상 가구를 만들어 구매일마다 그 이전 기록만으로 예측하고 실제 소진일과 비교한다(백테스트). 개발용 가구 400곳(구매 10,596건, seed 11)으로 튜닝하고 평가용 가구 400곳(구매 10,728건, seed 22)에서 한 번 채점한다. 오차율은 품목별 `|예상 - 실제 소진일|의 합 ÷ 실제 소진 기간의 합`의 세 품목 평균이다.

**사용 속도 추정: 방법별 최적 설정 (개발용)**

| 방법 | 최적 설정 | 오차율 | 날짜를 낸 비율 |
|---|---|---|---|
| **전체 기록 평균 (운영)** | - | 36.1% | 99.5% |
| 최근 기록 K일 평균 | 140일 | 36.1% | 99.5% |
| 지수 가중 평균 | 반감기 112일 | 36.2% | 99.5% |
| 최근 N일(달력) 평균 | 112일 | 36.5% | 99.5% |
| Croston-SBA | 평활 계수 0.1 | 38.7% | 99.5% |
| 중앙값 | 84일 | 49.2% | 78.8% |

**모델 비교 (평가용, 현재 대비 차이는 가구 단위 부트스트랩 95% 구간)**

| 후보 | 오차율 | 현재 대비 차이 [95% 구간] | 날짜를 낸 비율 | 달걀·간장·설탕 평균 절대오차(일) |
|---|---|---|---|---|
| 구매 간격(영수증만) | 60.9% | +26.9%p [+24.6, +29.0] | 69.5% | 5.3 · 63.4 · 63.2 |
| **전체 기록 평균 (운영)** | 36.9% | 기준 | 99.5% | 4.4 · 27.8 · 38.7 |
| 최근 K일 평균 [140] | 36.9% | 0.0%p [-0.0, +0.1] | 99.5% | 4.4 · 27.8 · 38.7 |
| 지수 가중 평균 [112] | 36.8% | -0.1%p [-0.4, 0.0] | 99.5% | 4.4 · 27.5 · 38.7 |
| 최근 N일 평균 [112] | 37.1% | +0.2%p [-0.2, +0.5] | 99.5% | 4.4 · 27.8 · 39.0 |
| Croston-SBA [0.1] | 39.3% | +2.4%p [+0.9, +4.0] | 99.5% | 4.7 · 30.8 · 40.4 |
| 중앙값 [28] | 55.6% | +16.9%p [+12.3, +22.4] | 77.5% | 4.8 · 46.8 · 50.7 |
| 구매 시 잔량 차분 | 34.9% | +0.3%p [-2.4, +3.3] | 89.1% | 4.3 · 26.7 · 38.7 |
| 현재 규칙 + 품목별 보정계수 | 36.8% | -0.1%p [-0.3, +0.1] | 99.5% | 4.4 · 27.6 · 38.6 |
| Gradient Boosting | 29.7% | **-7.2%p [-8.8, -5.7]** | 100.0% | 4.2 · 22.6 · 26.1 |
| Gradient Boosting (재고 단조 제약) | 29.8% | -7.2%p [-8.8, -5.7] | 100.0% | 4.2 · 22.6 · 26.2 |
| 오라클 (참고: 미래 기대 속도를 앎) | 17.2% | -19.7%p | 100.0% | 3.0 · 9.8 · 14.5 |

- **Gradient Boosting**: scikit-learn `HistGradientBoostingRegressor`(loss `absolute_error`, 학습률 0.05, 잎 15개, 잎당 최소 60건, 최대 400회·조기 종료). 특징 18개(재고, 기간별 평균 사용량, 안 쓴 날 비율, 마지막 사용 후 경과일 등)로 소진 일수의 로그값을 예측하고, 하이퍼파라미터는 가구 단위 5겹 교차검증으로 골랐다. 품목별 보정계수는 달걀 1.02·간장 1.06·설탕 0.98로 효과가 없었다.
- Gradient Boosting만 현재 규칙보다 뚜렷하게 정확하다. 그러나 이 이점은 **기록이 14일 미만인 신규 사용자**와 **쓴 날 위주로 기록하는 사용자**에 몰려 있고, 기록이 84일 이상이면 거의 같다.

**학습 데이터가 얼마나 있어야 머신러닝이 규칙을 앞서는가 (평가용)**

| 학습 가구 | 정답이 있는 구매 | Gradient Boosting | 현재 규칙 |
|---|---|---|---|
| 10 | 248건 | 43.9% | 36.9% |
| 25 | 677건 | 36.3% | 36.9% |
| 50 | 1,299건 | 32.7% | 36.9% |
| 100 | 2,669건 | 31.2% | 36.9% |
| 200 | 5,319건 | 30.4% | 36.9% |
| 400 | 10,596건 | 29.7% | 36.9% |

여기서 정답은 사용자가 '다 썼어요'를 기록한 **실제 소진일**이다. MealFit에는 아직 없고, 가상 데이터로 학습해 내보내면 실제 사용자가 아니라 시뮬레이션 가정을 배운 모델이 된다. 그래서 **규칙 모델을 유지**하고, 정답이 있는 구매가 약 1,000건 이상 쌓이면 같은 스크립트로 다시 비교한다.

**구매 간격 예상일: 최소 구매 횟수 (평가용, 실제 다음 구매일 대비)**

| 최소 구매 횟수 | 통계 | 날짜를 낸 비율 | 평균 절대오차(일) | 편향(일) |
|---|---|---|---|---|
| 2 | 중앙값 | 81.7% | 13.1 | -0.5 |
| **3 (운영)** | **중앙값** | 69.1% | 10.2 | -1.9 |
| 3 | 평균 | 69.1% | 10.5 | -0.2 |
| 4 | 중앙값 | 58.8% | 8.2 | -2.1 |
| 5 | 중앙값 | 50.6% | 6.6 | -1.6 |
| 6 | 중앙값 | 44.4% | 5.6 | -1.1 |

**관측이 짧을 때 직접 입력을 먼저 쓰는 규칙(관측 m일 미만)**: 직접 입력의 오차가 약 1.2~1.65배일 때는 m=14~28이 좋았지만(오차율 36.1% → 34.3~35.7%), 오차가 2배(σ 0.7) 이상이면 m=1(현재 순서)이 최선이었다. 실제 직접 입력의 정확도를 모르므로 현재 순서를 유지한다.

**권장 재구매일 안전 여유 (평가용, 미리 장볼 일수 1일)**

| 방식 | 달걀 품절률 | 간장 품절률 | 설탕 품절률 | 달걀·간장·설탕 평균 조기 일수 |
|---|---|---|---|---|
| 여유 없음 (이전 정의) | 29.7% | 33.0% | 32.6% | 4.9 · 27.6 · 35.7 |
| 고정 3일 | 10.5% | 27.6% | 29.0% | 6.5 · 28.3 · 36.8 |
| **예상 기간의 40% (운영)** | **6.1%** | **5.3%** | **8.0%** | 6.9 · 45.4 · 47.6 |

같은 품절률에서 기간 비례 방식이 가장 덜 일찍 사게 했다. 고정 일수는 달걀에는 효과가 있었지만 간장·설탕의 품절을 거의 줄이지 못했다. 개발용에서 '품목별 품절률 10% 이하' 중 가장 덜 일찍 사는 값으로 40%를 골랐고 평가용에서도 조건을 지켰다. 대가는 미리 사는 기간이다.

### 재현

```sh
python -m pip install -r experiments/repurchase/requirements.txt
python eval/evaluate.py                      # 보관 모델 비교 평가 (표준 라이브러리만)
python eval/model_selection.py               # 식별기 선택 실험 (scikit-learn)
python -m experiments.repurchase.run         # 재구매 비교·튜닝 (약 1분 반)
pip install -e ".[ocr]" && python -m mealfit_expiry ocr-setup
python eval/ocr_eval.py                      # OCR 인식 모델 비교
python eval/ocr_orientation.py               # 회전 보정 비교
python eval/ocr_tuning.py                    # 검출 설정 튜닝
```

보관 모델·식별기·재구매 실험 수치는 Python 3.13.18(numpy 2.5.3, pandas 3.0.5, scikit-learn 1.10.0)에서 다시 실행해 같은 값을 확인했다. OCR 수치는 PaddleOCR가 설치된 환경에서 재현하며, 위 값은 2026-12-14 실행 결과다. 모든 수치는 합성·가상 데이터 결과다.

</details>

<br>

<a name="stack"></a>
<h2 align="center">🛠 기술 스택</h2>

<p align="center">
  <img src="assets/readme-stack.png" alt="기술 스택: Python 3.12, Streamlit, PaddleOCR 3.3.2, 규칙 기반 예측 모델, scikit-learn 비교 실험, pytest" width="100%">
</p>

<details>
<summary><b>기술 스택 표 보기</b></summary>

<br>

| 구분 | 사용 기술 |
|---|---|
| 언어·실행 | Python 3.12 |
| 화면 | Streamlit |
| 딥러닝 OCR | PaddleOCR 3.3.2, PaddlePaddle 3.2.2(CPU) · 방향 분류 `PP-LCNet_x1_0_doc_ori`, 검출 `PP-OCRv3_mobile_det`, 인식 `korean_PP-OCRv5_mobile_rec` |
| 예측 모델 | 규칙 기반(기준표 JSON, 별칭 사전, 사용 이력 계산) |
| 비교 실험 | numpy, pandas, scikit-learn(`HistGradientBoostingRegressor`, kNN, 로지스틱 회귀 대조군), matplotlib |
| 테스트 | pytest (화면=함수 패리티 테스트 포함) |

</details>

<br>

<a name="team"></a>
<h2 align="center">👥 팀 구성</h2>

<p align="center">
  <img src="assets/readme-team.png" alt="팀 구성: 김영현(보관 모델·OCR), 백가연(기획·재구매 모델)" width="100%">
</p>

<br>

<a name="pipeline"></a>
<h2 align="center">🔁 작업 흐름</h2>

<p align="center">
  <img src="assets/work-pipeline.png" alt="작업 흐름: 조사·기획, 구현, 비교·튜닝, 평가, 기록·환류" width="100%">
</p>

<p align="center">평가에서 찾은 한계는 문서에 남기고 <b>설계 단계로 되돌립니다.</b></p>

<br>

<a name="run"></a>
<h2 align="center">🚀 로컬 실행</h2>

두 모델은 각자 독립으로 실행할 수 있고, 한 화면(`app.py`)에서 함께 볼 수도 있습니다.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py              # 재구매 예측 + 권장 보관 날짜 연동 화면
streamlit run app/streamlit_app.py          # 권장 보관 날짜 단독 화면
```

<details>
<summary><b>실행 방법과 검증 명령 상세 보기</b></summary>

<br>

#### 권장 보관 날짜 모델과 OCR

Python 3.12 이상.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m pytest
```

설치 없이 테스트만 돌릴 때는 `python -m pytest`만 실행해도 됩니다(`pyproject.toml`이 `src`를 경로에 추가).

##### 예측

```powershell
python -m mealfit_expiry predict --text "유정란 10구\n우유 1L" --purchase-date 2026-12-01
python -m mealfit_expiry predict --input receipt.json --output result.json
python -m mealfit_expiry coverage
python -m mealfit_expiry acceptance   # PRD 인수 사례 7건 재현
```

```python
from mealfit_expiry import ItemInput, ReceiptInput, predict_receipt

results = predict_receipt(ReceiptInput(purchase_date="2026-12-01", items=[
    ItemInput("유정란 10구", storage_location="FRIDGE", condition_confirmed=True, storage_started_on_purchase=True),
]))
results[0].date        # '2026-12-22'
results[0].to_dict()   # 원문·자동/적용 표준명·상태·근거·기준표 버전
```

##### 시연 화면 (Streamlit)

```powershell
streamlit run app/streamlit_app.py
```

① 영수증 텍스트를 붙여넣고 공통 구매일을 고릅니다(모르면 비워 둠). ② 품목별로 보관 장소·조건 확인·구매 직후 보관 여부·표시 기한·표준명 수정을 고릅니다. 보관 장소를 고르면 그 규칙의 조건을 볼 수 있습니다. ③ '예측하기'를 누르면 결과 표에 **첫 자동 판정**과 **현재 결과**가 나란히 보이고, 표준명을 고친 행에는 '사용자 수정'이 표시됩니다. 입력을 바꾸고 아직 다시 계산하지 않았으면 '직전 결과' 경고가 뜹니다.

화면은 입력만 모으고 판정은 `predict_receipt()`가 합니다. `tests/test_streamlit_parity.py`가 인수 사례 입력을 화면 위젯으로 넣어 두 결과가 같은지 확인합니다.

##### 영수증 사진 OCR (선택)

```powershell
pip install -e ".[ocr]"                    # PaddleOCR 3.3.2 + PaddlePaddle 3.2.2 (CPU)
python -m mealfit_expiry ocr-setup         # 모델 3개 받기 (최초 1회, ~/.mealfit/ocr-models)
python -m mealfit_expiry ocr receipt.jpg   # 사진 → 품목 줄 + 구매일 후보
python eval/ocr_eval.py                    # 합성 영수증 이미지로 OCR 평가
```

읽기 전에 문서 방향 분류기(`PP-LCNet_x1_0_doc_ori`, 6.6MB)가 돌아간 사진을 바로 세웁니다. 이전 버전에서 `ocr-setup`을 했다면 한 번 더 실행해 이 모델을 받아야 합니다. 기본 인식 모델은 `korean_PP-OCRv5_mobile_rec`입니다(흐린 사진에서 v3보다 정확, 약 2배 느림). `--rec-model korean_PP-OCRv3_mobile_rec` 또는 환경 변수 `MEALFIT_OCR_REC_MODEL`로 v3를 고를 수 있습니다. 두 모델을 다 받아 두면 `python eval/ocr_eval.py`가 항목별 비교 리포트(`eval/reports/…-compare.md`)까지 만듭니다. 리포트는 실행할 때 생성되며 저장소에는 올리지 않습니다.

###### 실제 영수증 사진 평가

```powershell
python eval/ocr_photo_eval.py --photos 사진폴더 --answers 정답.csv
```

- 사진 파일 이름(확장자 제외)이 정답 CSV의 `영수증ID`와 같아야 합니다(JPEG·PNG). 하위 폴더 이름(예: `밝음/`, `구겨짐/`)은 촬영 조건 묶음으로 쓰여 폴더별 결과표가 따로 생깁니다.
- 정답 CSV는 `eval/templates/real_receipts_template.csv` 형식이고, 사진을 보고 사람이 씁니다.
- 사진이 없는 영수증ID가 있으면 멈추고 목록을 알려 줍니다(`--skip-missing`으로 빼고 진행). 읽지 못한 사진은 품목을 하나도 못 읽은 것으로 채점하고 따로 표시합니다.
- 결과는 `eval/reports/<날짜>-ocr-photo.md`·`.json`에 생기며, 합성 이미지 평가와 같은 채점 함수를 씁니다. 표본이 작으면 95% 구간을 함께 보세요.

화면의 '사진에서 읽기'는 읽은 품목 줄과 구매일을 입력란에 채웁니다. 사용자가 확인·수정한 뒤 예측하며, 판정은 텍스트 입력과 같은 규칙 모델이 합니다. 자세한 내용은 Drive의 OCR 문서에 있습니다.

##### 평가·비교

```powershell
python eval/evaluate.py
```

`eval/data/` 아래 JSONL을 모두 읽어 본 모델과 비교 시스템(부분 일치·유사도 식별 변형, 기존 코드 경로)을 채점하고 `eval/reports/`에 리포트를 씁니다. 리포트는 저장소에 올리지 않으며, 결과 해석은 Drive의 EVALUATION 문서에 있습니다. 실제 영수증 정답은 `eval/templates/`의 CSV 양식(작성 방법은 Drive의 templates 문서)으로 받아 `python eval/import_csv.py`로 변환합니다.

##### 저수준 API

```python
from datetime import date
from mealfit_expiry import load_rule_table, period_dates

table = load_rule_table()                       # 버전·SHA-256 검증 후 로드
rule = table.by_name("달걀").rule_for("FRIDGE")
period_dates(date(2026, 12, 1), rule.duration_min, rule.duration_max, rule.duration_unit)
# (date(2026, 12, 22), date(2027, 1, 5))
```

#### 재구매 예측 모델과 연동 화면

장보기 당일 마감 재고와 개인 사용 이력으로 품목별 소진일과 권장 재구매일을 계산한다. 확인된 사용량 없이 같은 수량의 구매일만 3회 이상 있으면 구매 간격 예상일을 표시한다.

##### Streamlit에서 보기

저장소 루트에서 실행한다. Python 3.12에서 검증했다.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

첫 화면에서 달걀·간장·설탕 가상 사례 10건을 볼 수 있다. 사이드바에서 사례를 고르거나 같은 형식의 사용 이력 CSV를 올린다. 구매 직전 잔량을 고치면 날짜가 바뀌며, 전체 결과 CSV에는 현재 입력 파일에 적용한 수정 사항이 반영된다.

같은 화면의 '보관 날짜와 함께 보기'에서 보관 장소·조건을 고르면 보관 모델의 권장 보관 날짜가 소진일 옆에 나란히 나온다. 재료는 표준명이 정확히 같을 때만 연결한다(달걀·간장은 연결, 설탕은 보관 모델에 없어 연결하지 않음). 보관 장소는 기본이 '모름'이며 냉장으로 가정하지 않는다. 소진일이 보관 날짜보다 늦으면 '소진 전에 보관 기간이 지날 수 있음'을 알리고, 권장 재구매일은 바꾸지 않는다. 보관 모델이 날짜를 내지 못하면 그 사유를 그대로 보여 준다. 두 모델은 서로 수정하지 않으며 연결 코드는 `linkage/`에 있다.

##### CSV 실행과 검증

예측과 채점은 Python 3.10 이상의 표준 라이브러리로 실행할 수 있다.

```sh
python -m repurchase.cli --input fixtures/mealfit_synthetic_usage_history_v1.csv --output actual_repurchase.csv
python verify_repurchase.py fixtures/mealfit_expected_repurchase_v2.csv actual_repurchase.csv
```

첫 명령은 사례별 예측 한 행을 생성한다. 두 번째 명령은 10개 사례의 PASS/FAIL을 각각 출력한다. 모두 일치하면 마지막 줄은 `PASS: 10/10 cases passed`다. 검증기 종료 코드 1은 사례 또는 값 불일치, 2는 파일·형식 오류다.

입력 파일은 UTF-8 CSV로 저장한다. 한 `case_id` 안에서 사용자·표준 품목·단위를 동일하게 유지하고 마지막 행을 `PREDICT`로 쓴다. 이전 행에는 기준일보다 앞선 `OBSERVED_DAY`, `COMPLETE_CYCLE`, `PURCHASE_ONLY`가 올 수 있다. 빈 수량은 미상이고 0은 확인된 값이다. 10개 사례는 계산 규칙을 검사하는 가상 데이터다. [재구매 모델 SDD](https://docs.google.com/document/d/1FSCfoAio7yG6cKYnJ0-Q4tWVcKri19tnf1KBLLFQ0x8/edit)

##### 권장 재구매일과 안전 여유

권장 재구매일 = `예상 소진일 - 미리 장볼 일수 - 안전 여유`이고, 안전 여유는 `내림(소진까지 일수 × 0.4)`일이다. 비교·튜닝 실험(아래)에서 여유 없이 `예상 소진일 - 미리 장볼 일수`로 권장하면 권장일을 따라도 약 3건 중 1건이 그 전에 떨어졌고, 40%를 두면 품목별 5~8%로 줄었다. 예상 소진일은 바뀌지 않는다. 기대값은 `mealfit_expected_repurchase_v2.csv`다.

`--safety-ratio`로 비율을 바꾼다. `0`이면 여유 없이 계산하며 이전 기대값 `mealfit_expected_repurchase_v1.csv`와 일치한다. 화면에서는 사이드바 '안전 여유 (예상 기간 대비 %)'(기본 40)로 같은 값을 바꾼다.

```sh
python -m repurchase.cli --input fixtures/mealfit_synthetic_usage_history_v1.csv --output actual_repurchase_no_buffer.csv --safety-ratio 0
python verify_repurchase.py fixtures/mealfit_expected_repurchase_v1.csv actual_repurchase_no_buffer.csv
```

##### 모델 비교·튜닝 실험

실제 소진일을 아는 가상 가구를 시뮬레이션해, 구매일마다 그 이전 기록만으로 예측하고 실제 소진일과 비교한다(백테스트). 개발용 가구로 튜닝·선택하고 따로 만든 평가용 가구로 최종 성능을 잰다. 후보는 현재 규칙(전체 기록 평균), 최근 K일·달력 N일 평균, 지수 가중 평균, Croston-SBA, 중앙값, 구매 간격, 구매 시 잔량 차분, 품목별 보정계수, Gradient Boosting이다. 근거 우선순위, 구매 간격 규칙, 권장일 안전 여유도 같은 방식으로 튜닝한다.

```sh
python -m pip install -r experiments/repurchase/requirements.txt
python -m experiments.repurchase.run            # 약 2분, 결과는 experiments/repurchase/reports/
python -m experiments.repurchase.run --quick    # 가구 수를 줄인 빠른 확인
```

`reports/`에 실험별 CSV, 그림 4개, `summary.md`, 선택값과 실행 환경(`decision.json`)이 생긴다. 저장소에는 올리지 않으며 결과 해석은 Drive의 재구매 모델 비교·튜닝 실험 보고서에 있다. `tests/test_repurchase_experiment_parity.py`는 실험이 채점한 계산이 `repurchase.model.predict`와 같은지 확인한다.

</details>
