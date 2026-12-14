import csv
import sys
from collections import defaultdict
from decimal import Decimal, InvalidOperation
CASES = [f"EGG_{n:02d}" for n in range(1, 7)] + [
    "SOY_01", "SOY_02", "SUGAR_01", "SUGAR_02"]
FIELDS = ("basis", "observed_days", "observed_usage_qty", "stock_qty",
          "daily_usage_qty", "depletion_date", "recommended_buy_date", "interval_buy_date")
def read_rows(path, *, expected=False):
    columns = {f: "expected_" + f if expected and not f.startswith("observed_") else f
               for f in FIELDS}
    groups = defaultdict(list)
    with open(path, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        missing = ({"case_id"} | set(columns.values())) - set(header)
        if missing or len(set(header)) != len(header):
            raise ValueError(f"{path}: missing={sorted(missing)} or duplicate headers")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: wrong number of columns")
            groups[row["case_id"].strip()].append(
                {f: row[column].strip() for f, column in columns.items()})
    return groups
def value(field, raw):
    if raw == "":
        return None
    if field.endswith(("_days", "_qty")):
        number = Decimal(raw)
        if not number.is_finite():
            raise ValueError("non-finite number")
        return number
    return raw
def verify(expected, actual):
    if set(expected) != set(CASES) or any(len(v) != 1 for v in expected.values()):
        raise ValueError("Expected CSV must contain the 10 unique fixture cases")
    passed = 0
    for case in CASES:
        errors = []
        rows = actual.get(case, [])
        if len(rows) != 1:
            errors.append(f"expected 1 row, got {len(rows)}")
        else:
            for field in FIELDS:
                want = expected[case][0][field]
                got = rows[0][field]
                target = value(field, want)
                try:
                    match = value(field, got) == target
                except (InvalidOperation, ValueError):
                    match = False
                if not match:
                    errors.append(f"{field}: expected={want!r}, actual={got!r}")
        print(case, "FAIL" if errors else "PASS")
        for error in errors:
            print("  ", error)
        passed += int(not errors)
    extra = sorted(set(actual) - set(CASES))
    if extra:
        print("Unexpected case_id:", extra)
    ok = passed == len(CASES) and not extra
    print(f"{'PASS' if ok else 'FAIL'}: {passed}/{len(CASES)} cases passed")
    return 0 if ok else 1
if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python verify_repurchase.py EXPECTED.csv ACTUAL.csv", file=sys.stderr)
        sys.exit(2)
    try:
        expected = read_rows(sys.argv[1], expected=True)
        actual = read_rows(sys.argv[2])
        sys.exit(verify(expected, actual))
    except (OSError, UnicodeError, csv.Error, InvalidOperation, ValueError) as exc:
        print(f"CSV ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
