from django.test import TestCase
from .fuzzy_engine import compute_risk


class FuzzyEngineTest(TestCase):
    def test_compute_risk_basic(self):
        res = compute_risk(
            {
                "age": 30,
                "income": 2000,
                "loan_amount": 5000,
                "debt_ratio": 0.4,
                "credit_score": 600,
            }
        )
        self.assertIn("risk_score", res)
        self.assertTrue(0 <= res["risk_score"] <= 100)


