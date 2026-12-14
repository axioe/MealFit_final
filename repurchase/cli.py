import argparse
import os
import sys
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile

from .csv_io import read_cases, write_results
from .model import DEFAULT_SAFETY_RATIO, TUNED_SAFETY_RATIO, predict
from .types import InputError


def safety_ratio(raw: str) -> Fraction:
    """'0.4', '2/5', 'tuned'(실험으로 고른 값)을 받는다."""
    try:
        value = TUNED_SAFETY_RATIO if raw == "tuned" else Fraction(raw)
    except (ValueError, ZeroDivisionError):
        raise argparse.ArgumentTypeError("0 이상 1 미만의 숫자나 tuned를 입력하세요.") from None
    if not 0 <= value < 1:
        raise argparse.ArgumentTypeError("0 이상 1 미만의 숫자나 tuned를 입력하세요.")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="식재료 사용 이력으로 재구매 날짜를 예측합니다.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--safety-ratio", type=safety_ratio, default=DEFAULT_SAFETY_RATIO, metavar="비율",
        help="권장 재구매일을 소진까지 일수 × 비율(내림)만큼 더 앞당긴다. "
             f"기본 {float(DEFAULT_SAFETY_RATIO):g}(실험으로 고른 값, tuned와 같음). 0이면 여유 없이 계산한다.",
    )
    args = parser.parse_args(argv)
    temporary = None
    try:
        if args.input.resolve() == args.output.resolve():
            raise InputError("입력 파일과 출력 파일 경로를 다르게 지정하세요.")
        with args.input.open(encoding="utf-8-sig", newline="") as stream:
            cases = read_cases(stream)
        results = [predict(case.history, case.request, args.safety_ratio) for case in cases]
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", delete=False,
                                dir=args.output.parent) as stream:
            temporary = Path(stream.name)
            write_results(stream, results)
        os.replace(temporary, args.output)
    except (OSError, UnicodeError, InputError, ArithmeticError) as exc:
        print(f"예측 오류: {exc}", file=sys.stderr)
        return 2
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"{len(results)}개 사례 저장: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
