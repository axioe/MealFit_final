"""평가 데이터 채점과 시스템 비교 (SDD 9장).

    python eval/evaluate.py                         # eval/data 전체, 모든 시스템
    python eval/evaluate.py --systems mealfit legacy-stockin --out eval/reports

지표 (자동 판정만 채점):
- 재료명 자동 인식률 = 정답 표준명이 있는 품목 중 자동 표준명이 맞은 수 / 정답 표준명이 있는 품목 수
- 최종 결과 일치율   = 표준명(정답이 없으면 '연결 안 함'이 정답)·상태·날짜(또는 안내 사유)가 모두 맞은 수 / 전체 품목
- 날짜 금지 위반     = 날짜를 내면 안 되는 품목에 날짜를 낸 횟수
- 잘못된 날짜        = 날짜를 내야 하는 품목에 다른 날짜를 낸 횟수
실제(real)와 합성(synthetic), 개발(dev)과 평가(test)는 따로 집계한다.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mealfit_expiry import ItemInput, ReceiptInput, Ruleset, load_ruleset  # noqa: E402
from mealfit_expiry.models import Status  # noqa: E402

from eval.systems import Prediction, System, build_systems  # noqa: E402

STATUSES = {s.value for s in Status}
DATE_STATUSES = {"LABEL_DATE", "RECOMMENDED_DATE"}
SPLITS = ("dev", "test")
ORIGINS = ("real", "synthetic")


class DatasetError(ValueError):
    pass


@dataclass(frozen=True)
class Row:
    receipt_id: str
    split: str
    origin: str
    purchase_date: str | None
    as_of: str | None
    line_no: int
    raw_text: str
    input: dict
    gold: dict
    note: str
    file: str


@dataclass
class Score:
    receipts: int = 0
    items: int = 0
    recog_hits: int = 0
    recog_total: int = 0
    final_hits: int = 0
    date_violations: int = 0
    wrong_dates: int = 0
    missed_dates: int = 0
    failures: list = field(default_factory=list)

    def as_dict(self) -> dict:
        data = asdict(self)
        data.pop("failures")
        data["recognition_rate"] = _rate(self.recog_hits, self.recog_total)
        data["recognition_ci95"] = wilson(self.recog_hits, self.recog_total)
        data["final_match_rate"] = _rate(self.final_hits, self.items)
        data["final_match_ci95"] = wilson(self.final_hits, self.items)
        return data


def _rate(hits: int, total: int) -> float | None:
    return round(hits / total, 4) if total else None


def wilson(hits: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    """비율의 95% Wilson 신뢰구간. 표본이 작을 때 차이를 과대 해석하지 않기 위해 함께 표시한다."""
    if not total:
        return None
    p = hits / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def _pct_ci(hits: int, total: int) -> str:
    interval = wilson(hits, total)
    if interval is None:
        return "—"
    return f"{hits / total * 100:.1f}% ({hits}/{total}, CI {interval[0] * 100:.0f}–{interval[1] * 100:.0f}%)"


# --- 데이터 ------------------------------------------------------------------

def load_rows(paths: list[Path], ruleset: Ruleset) -> list[Row]:
    rows: list[Row] = []
    for path in paths:
        files = sorted(path.rglob("*.jsonl")) if path.is_dir() else [path]
        for file in files:
            for number, line in enumerate(file.read_text(encoding="utf-8-sig").splitlines(), start=1):
                if not line.strip():
                    continue
                try:
                    rows.append(_row(json.loads(line), file, ruleset))
                except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                    raise DatasetError(f"{file}:{number}: {error}") from error
    _check_rows(rows)
    return rows


def _row(data: dict, file: Path, ruleset: Ruleset) -> Row:
    gold = data["gold"]
    if data["split"] not in SPLITS or data["origin"] not in ORIGINS:
        raise ValueError(f"split/origin 값 오류: {data['split']}/{data['origin']}")
    if gold["status"] not in STATUSES:
        raise ValueError(f"알 수 없는 gold.status {gold['status']}")
    if gold["ingredient_id"] is not None and gold["ingredient_id"] not in ruleset.table.ingredients:
        raise ValueError(f"gold.ingredient_id {gold['ingredient_id']}가 기준표에 없음")
    if (gold["status"] in DATE_STATUSES) != (gold.get("date") is not None):
        raise ValueError("날짜 상태와 gold.date 유무가 맞지 않음")
    if data.get("reference_version") != ruleset.reference_version:
        raise ValueError(f"정답의 기준표 버전 {data.get('reference_version')} ≠ {ruleset.reference_version}")
    ItemInput.from_dict({"raw_text": data["raw_text"], **data["input"]})  # 입력 필드 검증
    return Row(receipt_id=data["receipt_id"], split=data["split"], origin=data["origin"],
               purchase_date=data.get("purchase_date"), as_of=data.get("as_of"), line_no=data["line_no"],
               raw_text=data["raw_text"], input=data["input"], gold=gold, note=data.get("note", ""),
               file=file.relative_to(ROOT).as_posix() if file.is_relative_to(ROOT) else str(file))


def _check_rows(rows: list[Row]) -> None:
    """영수증 단위 분리·행 번호·영수증 공통값 일관성 검사."""
    receipts: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        receipts[row.receipt_id].append(row)
    for receipt_id, items in receipts.items():
        splits = {r.split for r in items}
        if len(splits) > 1:
            raise DatasetError(f"영수증 {receipt_id}가 {sorted(splits)}에 걸쳐 있습니다 (영수증 단위 분리 위반)")
        if len({(r.purchase_date, r.as_of, r.origin) for r in items}) > 1:
            raise DatasetError(f"영수증 {receipt_id}의 구매일·기준일·출처가 행마다 다릅니다")
        numbers = sorted(r.line_no for r in items)
        if numbers != list(range(1, len(items) + 1)):
            raise DatasetError(f"영수증 {receipt_id}의 line_no가 1부터 연속이 아닙니다: {numbers}")


def group_receipts(rows: list[Row]) -> list[tuple[list[Row], ReceiptInput]]:
    grouped: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        grouped[row.receipt_id].append(row)
    out = []
    for receipt_id in sorted(grouped):
        items = sorted(grouped[receipt_id], key=lambda r: r.line_no)
        receipt = ReceiptInput(
            items=tuple(ItemInput.from_dict({"raw_text": r.raw_text, **r.input}) for r in items),
            purchase_date=items[0].purchase_date, as_of=items[0].as_of)
        out.append((items, receipt))
    return out


# --- 채점 ----------------------------------------------------------------------

def judge(row: Row, pred: Prediction) -> dict:
    gold = row.gold
    ingredient_ok = pred.ingredient_id == gold["ingredient_id"]
    status_ok = pred.status == gold["status"]
    if gold.get("date") is not None:
        detail_ok = pred.date == gold["date"]
    else:
        detail_ok = pred.reason_code == gold["reason_code"] and pred.date is None
    return dict(
        ingredient_ok=ingredient_ok,
        status_ok=status_ok,
        detail_ok=detail_ok,
        final_ok=ingredient_ok and status_ok and detail_ok,
        date_violation=gold.get("date") is None and pred.date is not None,
        wrong_date=gold.get("date") is not None and pred.date is not None and pred.date != gold["date"],
        missed_date=gold.get("date") is not None and pred.date is None,
    )


def evaluate(rows: list[Row], systems: dict[str, System]) -> dict:
    grouped = group_receipts(rows)
    report: dict = {"systems": {}, "items": []}
    per_item: dict[tuple[str, int], dict] = {}
    for name, system in systems.items():
        scores: dict[str, Score] = defaultdict(Score)
        for items, receipt in grouped:
            predictions = system.predict(receipt)
            if len(predictions) != len(items):
                raise RuntimeError(f"{name}: 결과 행 수가 입력과 다릅니다 ({receipt.items[0].raw_text}…)")
            bucket = f"{items[0].split}/{items[0].origin}"
            score = scores[bucket]
            score.receipts += 1
            for row, pred in zip(items, predictions):
                verdict = judge(row, pred)
                score.items += 1
                if row.gold["ingredient_id"] is not None:
                    score.recog_total += 1
                    score.recog_hits += verdict["ingredient_ok"]
                score.final_hits += verdict["final_ok"]
                score.date_violations += verdict["date_violation"]
                score.wrong_dates += verdict["wrong_date"]
                score.missed_dates += verdict["missed_date"]
                entry = per_item.setdefault((row.receipt_id, row.line_no), {
                    "receipt_id": row.receipt_id, "line_no": row.line_no, "split": row.split, "origin": row.origin,
                    "raw_text": row.raw_text, "gold": row.gold, "note": row.note, "predictions": {}})
                entry["predictions"][name] = {**asdict(pred), **verdict}
                if not verdict["final_ok"]:
                    score.failures.append((row, pred, verdict))
        report["systems"][name] = {
            "description": system.description,
            "buckets": {b: s.as_dict() for b, s in sorted(scores.items())},
            "_scores": scores,
        }
    report["items"] = [per_item[k] for k in sorted(per_item)]
    report["stress"] = stress_unknown_items(rows, systems)
    return report


def stress_unknown_items(rows: list[Row], systems: dict[str, System]) -> dict:
    """오식별 위험 점검: 정답이 '재료 확인 필요'인 품목(59종 밖·가공품)에 사용자가 조건 확인과
    '구매 직후 보관'을 모두 체크했다고 가정했을 때, 각 시스템이 날짜를 내는 건수.
    조건 확인 단계가 오식별을 얼마나 막아 주는지가 아니라, 확인을 무심코 통과했을 때의 노출을 본다."""
    targets = [r for r in rows if r.gold["status"] == "NEEDS_INGREDIENT" and r.input.get("label_date") is None]
    out = {"items": len(targets), "systems": {}}
    for name, system in systems.items():
        dated = []
        for row in targets:
            forced = {**row.input, "condition_confirmed": True, "storage_started_on_purchase": True}
            receipt = ReceiptInput(items=(ItemInput.from_dict({"raw_text": row.raw_text, **forced}),),
                                   purchase_date=row.purchase_date or "2026-12-01", as_of=row.as_of)
            pred = system.predict(receipt)[0]
            if pred.date is not None:
                dated.append({"receipt_id": row.receipt_id, "line_no": row.line_no, "raw_text": row.raw_text,
                              "predicted_ingredient_id": pred.ingredient_id, "date": pred.date})
        out["systems"][name] = dated
    return out


# --- 리포트 ------------------------------------------------------------------

def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _failure_kind(pred: Prediction, verdict: dict) -> str:
    kinds = []
    if not verdict["ingredient_ok"]:
        kinds.append("식별")
    if not verdict["status_ok"]:
        kinds.append("상태")
    if verdict["date_violation"]:
        kinds.append("날짜 금지 위반")
    elif verdict["wrong_date"]:
        kinds.append("날짜 다름")
    elif verdict["missed_date"]:
        kinds.append("날짜 누락")
    elif not verdict["detail_ok"]:
        kinds.append("사유")
    return "·".join(kinds)


def render_markdown(report: dict, meta: dict, ruleset: Ruleset) -> str:
    names = {i.ingredient_id: i.name for i in ruleset.table.ingredients.values()}
    lines = [
        f"# 평가 리포트 — {meta['reference_version']} / {meta['alias_version']}",
        "",
        "| 항목 | 값 |", "|---|---|",
        f"| 생성일 | {meta['generated_on']} |",
        f"| 커밋 | `{meta['commit']}`{' (작업 트리 변경 있음)' if meta['dirty'] else ''} |",
        f"| 명령 | `{meta['command']}` |",
        f"| 기준표 | `{meta['reference_version']}` (SHA-256 `{meta['rules_sha256'][:12]}…`) |",
        f"| 별칭 사전 | `{meta['alias_version']}` |",
        f"| 데이터 | {', '.join(meta['data_files'])} |",
        "",
        "> 이 지표는 기준표·입력 규칙을 얼마나 정확히 적용했는지를 잰 값이며, 식품이 실제로 변질되는 시점을 맞힌 비율이 아니다.",
    ]
    if not meta["has_real"]:
        lines += ["> **실제 영수증 평가 자료가 없다. 아래 수치는 모두 합성(synthetic) 데이터 결과이며 실제 성능은 미측정이다.**"]
    lines += ["", "## 1. 성능표", ""]
    buckets = sorted({b for s in report["systems"].values() for b in s["buckets"]})
    for bucket in buckets:
        sample = next(s["buckets"][bucket] for s in report["systems"].values() if bucket in s["buckets"])
        lines += [f"### {bucket} — 영수증 {sample['receipts']}장 / 품목 {sample['items']}건", "",
                  "| 시스템 | 재료명 자동 인식률 | 최종 결과 일치율 | 날짜 금지 위반 | 잘못된 날짜 | 날짜 누락 |",
                  "|---|---|---|---|---|---|"]
        for name, system in report["systems"].items():
            s = system["buckets"].get(bucket)
            if not s:
                continue
            lines.append(
                f"| {name} | {_pct_ci(s['recog_hits'], s['recog_total'])} | "
                f"{_pct_ci(s['final_hits'], s['items'])} | {s['date_violations']} | "
                f"{s['wrong_dates']} | {s['missed_dates']} |")
        lines += ["", "CI: 95% Wilson 신뢰구간. 표본이 작아 구간이 겹치는 차이는 우열로 해석하지 않는다.", ""]
    lines += ["시스템 설명:", ""]
    lines += [f"- **{name}** — {system['description']}" for name, system in report["systems"].items()]

    lines += ["", "## 2. 실패 사례", ""]
    for name, system in report["systems"].items():
        failures = [f for score in system["_scores"].values() for f in score.failures]
        lines += [f"### {name} — {len(failures)}건", ""]
        if not failures:
            lines += ["없음", ""]
            continue
        lines += ["| 영수증 | 원문 | 정답 | 예측 | 차이 |", "|---|---|---|---|---|"]
        for row, pred, verdict in sorted(failures, key=lambda f: (f[0].split, f[0].receipt_id, f[0].line_no)):
            gold = row.gold
            gold_text = f"{names.get(gold['ingredient_id'], '없음')} / {gold['status']} / {gold.get('date') or gold['reason_code']}"
            pred_text = f"{names.get(pred.ingredient_id, '없음')} / {pred.status} / {pred.date or pred.reason_code}"
            lines.append(f"| {row.split} {row.receipt_id}#{row.line_no} | {row.raw_text} | {gold_text} | {pred_text} | "
                         f"{_failure_kind(pred, verdict)} |")
        lines.append("")

    stress = report["stress"]
    lines += ["## 3. 오식별 위험 점검", "",
              f"정답이 '재료 확인 필요'인 품목 {stress['items']}건(59종 밖·가공품)에 대해, 사용자가 조건 확인과 "
              "'구매 직후 보관'을 모두 체크했다고 가정하고 다시 판정했다. 날짜가 나오면 다른 재료의 규칙이 적용된 것이다.", "",
              "| 시스템 | 날짜를 낸 건수 | 품목 (연결된 재료) |", "|---|---|---|"]
    for name, dated in stress["systems"].items():
        detail = ", ".join(f"{d['raw_text']} ({names.get(d['predicted_ingredient_id'], '?')})" for d in dated) or "—"
        lines.append(f"| {name} | {len(dated)} / {stress['items']} | {detail} |")
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", nargs="+", type=Path, default=[ROOT / "eval" / "data"])
    parser.add_argument("--systems", nargs="+", default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "eval" / "reports")
    parser.add_argument("--name", default=None, help="리포트 파일 이름 (기본: 날짜-기준표 버전)")
    parser.add_argument("--rules", type=Path)
    parser.add_argument("--rules-sha256")
    parser.add_argument("--aliases", type=Path)
    args = parser.parse_args(argv)

    ruleset = load_ruleset(args.rules, args.aliases, expected_sha256=args.rules_sha256)
    rows = load_rows(args.data, ruleset)
    if not rows:
        raise SystemExit("평가 데이터가 없습니다")
    systems = build_systems(ruleset)
    if args.systems:
        unknown = set(args.systems) - set(systems)
        if unknown:
            raise SystemExit(f"알 수 없는 시스템: {sorted(unknown)} (가능: {sorted(systems)})")
        systems = {k: systems[k] for k in args.systems}

    report = evaluate(rows, systems)
    meta = {
        "generated_on": date.today().isoformat(),
        "commit": _git("rev-parse", "--short", "HEAD"),
        # 결과에 영향을 주는 경로만 본다(추적되지 않은 평가 데이터도 포함).
        "dirty": bool(_git("status", "--porcelain", "--", "src", "eval/data", "eval/evaluate.py", "eval/systems.py",
                           "eval/baselines")),
        "command": "python eval/evaluate.py " + " ".join(argv if argv is not None else sys.argv[1:]),
        "reference_version": ruleset.reference_version,
        "rules_sha256": ruleset.table.sha256,
        "alias_version": ruleset.alias_version,
        "data_files": sorted({r.file for r in rows}),
        "has_real": any(r.origin == "real" for r in rows),
    }
    name = args.name or f"{meta['generated_on']}-{ruleset.reference_version}"
    args.out.mkdir(parents=True, exist_ok=True)
    markdown = render_markdown(report, meta, ruleset)
    (args.out / f"{name}.md").write_text(markdown, encoding="utf-8")
    serializable = {"meta": meta, "systems": {k: {kk: vv for kk, vv in v.items() if kk != "_scores"}
                                              for k, v in report["systems"].items()},
                    "stress": report["stress"], "items": report["items"]}
    (args.out / f"{name}.json").write_text(json.dumps(serializable, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    sys.stdout.reconfigure(encoding="utf-8")
    for system_name, system in report["systems"].items():
        for bucket, s in system["buckets"].items():
            print(f"{system_name:18} {bucket:16} 인식 {_pct(s['recognition_rate']):>6} 일치 {_pct(s['final_match_rate']):>6} "
                  f"금지위반 {s['date_violations']} 오날짜 {s['wrong_dates']} 누락 {s['missed_dates']}")
    print(f"리포트: {(args.out / f'{name}.md').relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out / f'{name}.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
