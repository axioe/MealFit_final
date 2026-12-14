import argparse
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from .csv_io import read_cases, write_results
from .model import predict
from .types import InputError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="식재료 사용 이력으로 재구매 날짜를 예측합니다.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    temporary = None
    try:
        if args.input.resolve() == args.output.resolve():
            raise InputError("입력 파일과 출력 파일 경로를 다르게 지정하세요.")
        with args.input.open(encoding="utf-8-sig", newline="") as stream:
            cases = read_cases(stream)
        results = [predict(case.history, case.request) for case in cases]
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
