"""비교·튜닝 실험이 운영 모델과 같은 계산을 채점했는지 확인한다.

experiments/repurchase의 '전체 평균(현재)' 후보와 근거 선택 순서를 가상 가구 사례에 적용한 값이
repurchase.model.predict 결과(예상 소진일, 권장 재구매일, 안전 여유 포함)와 같아야 한다.
"""
import math
import unittest
from datetime import timedelta
from decimal import Decimal
from fractions import Fraction

try:
    import numpy  # noqa: F401
except ImportError:  # 실험 코드는 numpy가 필요하다.
    numpy = None

from repurchase.model import TUNED_SAFETY_RATIO, predict
from repurchase.types import Event


def to_events(ep):
    from experiments.repurchase.simulate import START

    s = ep.series
    base = dict(case_id="SIM", user_id=f"h{s.household}", ingredient=s.ingredient.name,
                unit=s.ingredient.unit, receipt_name=None, lead_days=None, reported_pack_days=None,
                period_start=None, stock_before_qty=None, purchase_qty=None, usage_qty=None, line=0)
    day = lambda d: START + timedelta(days=int(d))  # noqa: E731
    history = [Event(**base | dict(record_type="OBSERVED_DAY", date=day(d),
                                   stock_before_qty=Decimal(int(s.stock_start[d])),
                                   purchase_qty=Decimal(int(s.purchase[d])),
                                   usage_qty=Decimal(int(s.logged_use[d]))))
               for d in ep.obs_days]
    history += [Event(**base | dict(record_type="COMPLETE_CYCLE", date=day(end), period_start=day(start),
                                    usage_qty=Decimal(used)))
                for start, end, used in s.cycles if end < ep.t]
    request = Event(**base | dict(
        record_type="PREDICT", date=day(ep.t), stock_before_qty=Decimal(ep.stock - ep.purchase_qty),
        purchase_qty=Decimal(ep.purchase_qty), lead_days=1,
        reported_pack_days=Decimal(s.reported_pack_days) if s.reported_pack_days else None))
    return history, request


@unittest.skipIf(numpy is None, "numpy 필요")
class ExperimentParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments.repurchase.simulate import episodes, simulate

        cls.eps = episodes(simulate(12, seed=5))

    def test_current_rule_and_buffer_match_production(self):
        from experiments.repurchase import estimators as est
        from experiments.repurchase.estimators import policy_days

        checked = 0
        for ep in self.eps:
            history, request = to_events(ep)
            expected_days = policy_days(ep, 1)  # 현재 운영 순서: 일별 기록 → 소진 기간 → 직접 입력
            for ratio in (Fraction(0), TUNED_SAFETY_RATIO):
                result = predict(history, request, ratio)
                if math.isnan(expected_days):
                    self.assertIsNone(result.depletion_date)
                    continue
                self.assertEqual((result.depletion_date - request.date).days, expected_days)
                buffer = math.floor(float(ratio) * expected_days + est.EPS)
                self.assertEqual((result.recommended_buy_date - request.date).days,
                                 max(0, expected_days - 1 - buffer))
            checked += 1
        self.assertGreater(checked, 200)


if __name__ == "__main__":
    unittest.main()
