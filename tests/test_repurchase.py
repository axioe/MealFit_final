import csv
import io
import unittest
from contextlib import redirect_stderr
from datetime import date
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from repurchase.cli import main
from repurchase.csv_io import INPUT_FIELDS, read_cases
from repurchase.model import dates_for_stock, predict
from repurchase.types import InputError


def case_csv(*rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=INPUT_FIELDS)
    writer.writeheader()
    for kind, day, fields in rows:
        writer.writerow(dict(case_id="A", user_id="u", ingredient="달걀", unit="개",
                             record_type=kind, date=day, **fields))
    stream.seek(0)
    return stream


class RepurchaseTests(unittest.TestCase):
    def test_duplicate_days_and_unobserved_days(self):
        measured = ("OBSERVED_DAY", "2026-09-01",
                    dict(stock_before_qty=5, purchase_qty=0, usage_qty=2))
        unknown = ("OBSERVED_DAY", "2026-09-02", dict(stock_before_qty=3, purchase_qty=0))
        empty = ("OBSERVED_DAY", "2026-09-03", dict(stock_before_qty=0, purchase_qty=0, usage_qty=0))
        request = ("PREDICT", "2026-09-04", dict(stock_before_qty=0, purchase_qty=10))
        case, = read_cases(case_csv(measured, measured, unknown, empty, request))
        result = predict(case.history, case.request)
        self.assertEqual((result.observed_days, result.daily_usage_qty), (1, 2))
        conflict = (measured[0], measured[1], dict(measured[2], usage_qty=1))
        with self.assertRaisesRegex(InputError, "3행.*usage_qty"):
            read_cases(case_csv(measured, conflict, request))

    def test_overlapping_confirmed_cycles(self):
        def cycle(start, end):
            return "COMPLETE_CYCLE", end, dict(period_start=start, usage_qty=4)
        with self.assertRaisesRegex(InputError, "3행.*period_start"):
            read_cases(case_csv(cycle("2026-03-01", "2026-03-04"), cycle("2026-03-04", "2026-03-06"),
                                ("PREDICT", "2026-03-07", dict(purchase_qty=5))))

    def test_interval_rounding_and_pack_filter(self):
        rows = [("PURCHASE_ONLY", f"2026-07-{day}", dict(purchase_qty=qty))
                for day, qty in [("01", 5), ("03", 5), ("03", 5), ("04", 20)]]
        rows.append(("PREDICT", "2026-07-06", dict(purchase_qty=5, lead_days=2)))
        case, = read_cases(case_csv(*rows))
        result = predict(case.history, case.request)
        self.assertEqual(result.interval_buy_date, date(2026, 7, 9))
        self.assertEqual(result.comparable_purchase_count, 3)
        self.assertIsNone(result.recommended_buy_date)

    def test_zero_stock_and_lead_clamp(self):
        anchor = date(2026, 7, 6)
        self.assertEqual(dates_for_stock(anchor, None, Fraction(1), 1), (None, None))
        self.assertEqual(dates_for_stock(anchor, Decimal(0), None, 1), (None, anchor))
        self.assertEqual(dates_for_stock(anchor, Decimal(0), Fraction(1), 1), (anchor, anchor))
        self.assertEqual(dates_for_stock(anchor, Decimal(2), Fraction(2, 3), 8),
                         (date(2026, 7, 9), anchor))

    def test_remaining_stock_is_not_rounded_before_ceiling(self):
        request = ("PREDICT", "2026-09-04",
                   dict(stock_before_qty="1e-29", purchase_qty=1, reported_pack_days=1))
        case, = read_cases(case_csv(request))
        self.assertEqual(predict(case.history, case.request).depletion_date, date(2026, 9, 6))

    def test_cli_keeps_previous_result_on_bad_input(self):
        with TemporaryDirectory() as folder:
            source, output = Path(folder) / "input.csv", Path(folder) / "result.csv"
            source.write_text(case_csv(("PREDICT", "2026-09-04", dict(purchase_qty=-1))).getvalue(),
                              encoding="utf-8-sig")
            output.write_bytes(b"previous")
            with redirect_stderr(io.StringIO()):
                self.assertEqual(main(["--input", str(source), "--output", str(output)]), 2)
            self.assertEqual(output.read_bytes(), b"previous")


class SafetyRatioTests(unittest.TestCase):
    """실험 E8에서 고른 안전 여유(예상 기간의 40%, 내림)가 기본으로 권장일을 앞당긴다. 0이면 끈다."""

    def test_buffer_is_floor_of_ratio_times_days(self):
        anchor = date(2026, 12, 14)
        ratio = Fraction(2, 5)
        # 5일분 → 여유 2일, 40일분 → 16일, 2일분 → 내림 0일(권장일은 하루 전 그대로)
        self.assertEqual(dates_for_stock(anchor, Decimal(10), Fraction(2), 1, ratio),
                         (date(2026, 12, 19), date(2026, 12, 16)))
        self.assertEqual(dates_for_stock(anchor, Decimal(200), Fraction(5), 1, ratio),
                         (date(2027, 1, 23), date(2027, 1, 6)))
        self.assertEqual(dates_for_stock(anchor, Decimal(2), Fraction(1), 1, ratio),
                         (date(2026, 12, 16), date(2026, 12, 15)))
        self.assertEqual(dates_for_stock(anchor, Decimal(10), Fraction(2), 1, Fraction(0)),
                         (date(2026, 12, 19), date(2026, 12, 18)))
        self.assertEqual(dates_for_stock(anchor, Decimal(10), Fraction(2), 1),
                         dates_for_stock(anchor, Decimal(10), Fraction(2), 1, ratio))

    def test_predict_reports_applied_buffer_and_rejects_bad_ratio(self):
        request = ("PREDICT", "2026-12-14", dict(stock_before_qty=0, purchase_qty=10,
                                                 reported_pack_days=5, lead_days=1))
        case, = read_cases(case_csv(request))
        self.assertEqual(predict(case.history, case.request).safety_days, 2)
        self.assertEqual(predict(case.history, case.request, Fraction(0)).safety_days, 0)
        with self.assertRaises(ValueError):
            predict(case.history, case.request, Fraction(1))

    def test_cli_default_matches_v2_and_zero_matches_v1(self):
        root = Path(__file__).resolve().parents[1] / "fixtures"

        def recommended(*extra):
            with TemporaryDirectory() as folder:
                output = Path(folder) / "result.csv"
                self.assertEqual(main(["--input", str(root / "mealfit_synthetic_usage_history_v1.csv"),
                                       "--output", str(output), *extra]), 0)
                with output.open(encoding="utf-8") as stream:
                    return {row["case_id"]: row["recommended_buy_date"] for row in csv.DictReader(stream)}

        def expected(name):
            with (root / name).open(encoding="utf-8-sig") as stream:
                return {row["case_id"]: row["expected_recommended_buy_date"] for row in csv.DictReader(stream)}

        self.assertEqual(recommended(), expected("mealfit_expected_repurchase_v2.csv"))
        self.assertEqual(recommended("--safety-ratio", "tuned"), expected("mealfit_expected_repurchase_v2.csv"))
        self.assertEqual(recommended("--safety-ratio", "0"), expected("mealfit_expected_repurchase_v1.csv"))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["--input", "x.csv", "--output", "y.csv", "--safety-ratio", "1"])
