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
