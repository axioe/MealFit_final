"""식별 모델 선택·튜닝 실험: 같은 판정 엔진에서 식별기만 바꿔 규칙 모델과 학습 모델을 비교한다.

후보 (모두 정규화된 품목명을 받아 표준 재료 하나 또는 '재료 확인 필요'를 돌려준다):
  exact          표준명·검증 별칭 완전 일치 (본 모델)
  exact-nolias   별칭 없이 표준명만 완전 일치 (별칭의 기여를 보는 대조군)
  substring      가장 긴 표준명·별칭 부분 포함
  fuzzy          difflib 유사도 ≥ cutoff
  knn            글자 n-gram TF-IDF 코사인 최근접 ≥ θ        (표준명·별칭 문자열로 '학습')
  logreg         글자 n-gram TF-IDF + 로지스틱 회귀, 최대 확률 ≥ θ

튜닝과 선택은 개발셋(dev)만 쓴다. 선택 기준은 ① 개발셋 날짜 금지 위반 0, ② 오식별 위험 점검(개발셋) 0,
③ 그 안에서 개발셋 최종 결과 일치율 최대, ④ 같으면 더 보수적인 값(큰 θ·cutoff). 선택된 설정 하나만 평가셋(test)을 채점한다.
학습 문자열은 표준명·별칭과 그것을 흔든 합성 변형뿐이고, 개발·평가 영수증 품목은 학습에 쓰지 않는다.

사용: python eval/model_selection.py [--out DIR]   (scikit-learn 필요)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "eval")]

import numpy as np  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from evaluate import evaluate, load_rows  # noqa: E402
from mealfit_expiry import load_ruleset  # noqa: E402
from mealfit_expiry.matcher import AliasTable, ExactAliasMatcher, MatchResult  # noqa: E402
from mealfit_expiry.models import MatchMethod  # noqa: E402
from mealfit_expiry.normalize import compact, normalize_text  # noqa: E402
from systems import FuzzyMatcher, SubstringMatcher, _engine_system  # noqa: E402

NGRAMS = ((1, 2), (1, 3), (2, 3))
LR_C = (1.0, 10.0, 100.0)
THETAS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
CUTOFFS = (0.5, 0.6, 0.7, 0.8, 0.9)
# 영수증에 흔한 수식어(개발·평가 영수증에서 가져오지 않은 일반 표현)
DESCRIPTORS = ("국산", "수입", "유기농", "냉동", "냉장", "햇", "생", "프리미엄", "대", "소")


def training_set(ruleset, per_string: int = 10, seed: int = 0) -> tuple[list[str], list[int]]:
    """표준명·별칭과, 글자 빠짐·바뀜·수식어를 더한 합성 변형. 정답 영수증은 쓰지 않는다."""
    rng = random.Random(seed)
    base = {}
    for ing in ruleset.table.ingredients.values():
        base.setdefault(compact(normalize_text(ing.name)), ing.ingredient_id)
    for alias in ruleset.aliases.aliases:
        base.setdefault(compact(normalize_text(alias.alias)), alias.ingredient_id)
    alphabet = sorted({c for k in base for c in k})
    texts, labels = [], []
    for key, ingredient_id in sorted(base.items()):
        texts.append(key), labels.append(ingredient_id)
        for _ in range(per_string):
            s = key
            kind = rng.choice(("drop", "swap", "descriptor", "descriptor"))
            if kind == "drop" and len(s) >= 3:
                i = rng.randrange(len(s)); s = s[:i] + s[i + 1:]
            elif kind == "swap" and len(s) >= 2:
                i = rng.randrange(len(s)); s = s[:i] + rng.choice(alphabet) + s[i + 1:]
            else:
                word = rng.choice(DESCRIPTORS)
                s = word + s if rng.random() < 0.5 else s + word
            texts.append(s), labels.append(ingredient_id)
    return texts, labels


class _ScoredMatcher:
    """점수 기반 식별기의 공통부: 점수 ≥ θ이면 연결, 아니면 '재료 확인 필요'."""

    method = MatchMethod.FUZZY

    def __init__(self, ruleset, theta: float):
        self._ruleset, self.theta, self._cache = ruleset, theta, {}

    def _score(self, key: str) -> tuple[int, float]:
        raise NotImplementedError

    def match(self, normalized: str) -> MatchResult:
        key = compact(normalized)
        if not key:
            return MatchResult(None, MatchMethod.NONE)
        if key not in self._cache:
            self._cache[key] = self._score(key)
        ingredient_id, score = self._cache[key]
        if score < self.theta:
            return MatchResult(None, MatchMethod.NONE)
        return MatchResult(self._ruleset.ingredient_ref(ingredient_id), self.method)


class KnnMatcher(_ScoredMatcher):
    name = "knn"

    def __init__(self, ruleset, ngram, theta, texts, labels):
        super().__init__(ruleset, theta)
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram, sublinear_tf=True)
        self.x, self.labels = self.vec.fit_transform(texts), np.asarray(labels)

    def _score(self, key):
        sims = (self.x @ self.vec.transform([key]).T).toarray().ravel()
        best = int(sims.argmax())
        return int(self.labels[best]), float(sims[best])


class LogRegMatcher(_ScoredMatcher):
    name = "logreg"

    def __init__(self, ruleset, ngram, C, theta, texts, labels):
        super().__init__(ruleset, theta)
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram, sublinear_tf=True)
        self.clf = LogisticRegression(C=C, max_iter=3000)
        self.clf.fit(self.vec.fit_transform(texts), labels)

    def _score(self, key):
        proba = self.clf.predict_proba(self.vec.transform([key]))[0]
        best = int(proba.argmax())
        return int(self.clf.classes_[best]), float(proba[best])


def score_system(name: str, matcher, ruleset, rows: dict) -> dict:
    """한 식별기를 dev·test에서 채점해 핵심 지표만 모은다."""
    system = _engine_system(name, name, ruleset, matcher)
    out = {}
    for split, split_rows in rows.items():
        report = evaluate(split_rows, {name: system})
        bucket = next(iter(report["systems"][name]["buckets"].values()))
        out[split] = dict(
            items=bucket["items"], final_hits=bucket["final_hits"], final=bucket["final_match_rate"],
            final_ci=bucket["final_match_ci95"], recog=bucket["recognition_rate"],
            recog_hits=bucket["recog_hits"], recog_total=bucket["recog_total"],
            date_violations=bucket["date_violations"], wrong_dates=bucket["wrong_dates"],
            missed_dates=bucket["missed_dates"],
            stress=len(report["stress"]["systems"][name]), stress_total=report["stress"]["items"])
    return out


def pick(candidates: list[dict]) -> dict:
    """개발셋 기준 선택: 안전(위반·오식별 0) → 일치율 최대 → 더 보수적인(큰) 임계값."""
    def key(c):
        d = c["scores"]["dev"]
        return (d["date_violations"] + d["stress"], -d["final_hits"], -c["params"].get("theta", c["params"].get("cutoff", 0)))
    return min(candidates, key=key)


def run(out: Path) -> dict:
    ruleset = load_ruleset()
    paths = sorted((ROOT / "eval" / "data").rglob("*.jsonl"))
    all_rows = load_rows(paths, ruleset)
    rows = {s: [r for r in all_rows if r.split == s] for s in ("dev", "test")}
    texts, labels = training_set(ruleset)
    result: dict = dict(train_strings=len(texts), classes=len(set(labels)),
                        dev_items=len(rows["dev"]), test_items=len(rows["test"]), grid={}, chosen={}, fixed={})

    # 1) 고정 후보(튜닝할 값이 없는 것)
    fixed = {
        "exact": ExactAliasMatcher(ruleset.table, ruleset.aliases),
        "exact-nolias": ExactAliasMatcher(ruleset.table, AliasTable(ruleset.alias_version, ruleset.reference_version, ())),
        "substring": SubstringMatcher(ruleset),
    }
    for name, matcher in fixed.items():
        result["fixed"][name] = score_system(name, matcher, ruleset, rows)

    # 2) 튜닝 후보: 개발셋으로 격자 탐색
    grids: dict[str, list[dict]] = {"fuzzy": [], "knn": [], "logreg": []}
    for cutoff in CUTOFFS:
        grids["fuzzy"].append(dict(params=dict(cutoff=cutoff),
                                   scores=score_system("fuzzy", FuzzyMatcher(ruleset, cutoff), ruleset, rows)))
    for ngram in NGRAMS:
        knn = KnnMatcher(ruleset, ngram, 0.0, texts, labels)
        for theta in THETAS:
            knn.theta = theta
            grids["knn"].append(dict(params=dict(ngram=list(ngram), theta=theta),
                                     scores=score_system("knn", knn, ruleset, rows)))
        for C in LR_C:
            started = time.perf_counter()
            lr = LogRegMatcher(ruleset, ngram, C, 0.0, texts, labels)
            fit_seconds = time.perf_counter() - started
            for theta in THETAS:
                lr.theta = theta
                grids["logreg"].append(dict(params=dict(ngram=list(ngram), C=C, theta=theta, fit_seconds=round(fit_seconds, 2)),
                                            scores=score_system("logreg", lr, ruleset, rows)))
    result["grid"] = grids
    for family, candidates in grids.items():
        result["chosen"][family] = pick(candidates)

    # 3) 실행 시간 (정규화된 품목명 1건)
    probe = [compact(normalize_text(r.raw_text)) for r in rows["test"]]
    timers = {"exact": fixed["exact"]}
    best_knn = result["chosen"]["knn"]["params"]
    best_lr = result["chosen"]["logreg"]["params"]
    timers["fuzzy"] = FuzzyMatcher(ruleset, result["chosen"]["fuzzy"]["params"]["cutoff"])
    timers["knn"] = KnnMatcher(ruleset, tuple(best_knn["ngram"]), best_knn["theta"], texts, labels)
    timers["logreg"] = LogRegMatcher(ruleset, tuple(best_lr["ngram"]), best_lr["C"], best_lr["theta"], texts, labels)
    result["ms_per_item"] = {}
    for name, matcher in timers.items():
        started = time.perf_counter()
        for _ in range(20):
            for text in probe:
                matcher._cache.clear() if hasattr(matcher, "_cache") else None
                matcher.match(text)
        result["ms_per_item"][name] = round((time.perf_counter() - started) / (20 * len(probe)) * 1000, 3)

    out.mkdir(parents=True, exist_ok=True)
    (out / "model_selection.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


def _pct(v):
    return "-" if v is None else f"{v * 100:.1f}%"


def summarize(result: dict) -> str:
    lines = [f"학습 문자열 {result['train_strings']}개 / 클래스 {result['classes']} / dev {result['dev_items']}건 / test {result['test_items']}건", ""]
    lines.append("| 후보 | 설정 | dev 일치 | dev 위반 | dev 오식별 | test 인식 | test 일치 | test 위반 | test 오식별 | 잘못된 날짜 | 날짜 누락 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")

    def row(name, setting, s):
        d, t = s["dev"], s["test"]
        lines.append(f"| {name} | {setting} | {_pct(d['final'])} | {d['date_violations']} | {d['stress']}/{d['stress_total']} | "
                     f"{_pct(t['recog'])} | {_pct(t['final'])} ({t['final_hits']}/{t['items']}) | {t['date_violations']} | "
                     f"{t['stress']}/{t['stress_total']} | {t['wrong_dates']} | {t['missed_dates']} |")

    for name, scores in result["fixed"].items():
        row(name, "-", scores)
    for family, chosen in result["chosen"].items():
        row(family, json.dumps(chosen["params"], ensure_ascii=False), chosen["scores"])
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "eval" / "reports")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    result = run(args.out)
    print(summarize(result))
    print("ms/건:", result["ms_per_item"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
