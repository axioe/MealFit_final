# 비교 기준: 기존 MealFit 보관 기간 코드 (수정 금지)

`axioe/MEALFIT_DL_LLM` @ `fc170d7eec0a707925de64eee811efd04c26c32a`의 `ai-service/mealfit_ai/`에서 아래 파일을
바이트 그대로 복사했다. git blob SHA-1이 원본 tree와 같음을 확인했다.

| 파일 | blob SHA-1 |
|---|---|
| `mealfit_ai/errors.py` | `82c73acbf57d6251a1bfb37fd29299a36b50b74c` |
| `mealfit_ai/services/storage_rule_service.py` | `765d95791545a5c72bfb817b0491aa0c6e55defe` |
| `mealfit_ai/services/label_ingredient_service.py` | `f568c4b0a9257a078787738a4370b3527c850523` |
| `mealfit_ai/services/storage_rules.json` | `a1fd56fc1925e13c194e319e40642f1146d50e28` |
| `mealfit_ai/services/__init__.py` | `e69de29bb2d1d6434b8b29ae775ad8c2e48c5391` (빈 파일) |

`mealfit_ai/__init__.py`는 원본(Flask 앱 구성, 6,958 bytes)을 가져오지 않고 빈 파일로 두었다.
비교에 필요한 두 서비스는 패키지 초기화 코드에 의존하지 않는다.

이 코드는 평가 비교(`eval/systems.py`의 `legacy-stockin`)에서만 쓰고 모델 패키지(`src/`)는 import하지 않는다.
