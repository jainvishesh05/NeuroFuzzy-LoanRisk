from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple
import math


def gaussian(x: float, mean: float, sigma: float) -> float:
    """Gaussian membership function."""
    if sigma <= 0:
        return 0.0
    return math.exp(-0.5 * ((x - mean) / sigma) ** 2)


@dataclass
class FuzzyTerm:
    name: str
    mf: Callable[[float], float]

    def degree(self, x: float) -> float:
        return float(self.mf(x))


@dataclass
class FuzzyVariable:
    name: str
    terms: Dict[str, FuzzyTerm]

    def fuzzify(self, x: float) -> Dict[str, float]:
        return {term_name: term.degree(x) for term_name, term in self.terms.items()}


@dataclass
class FuzzyRule:
    description: str
    antecedents: List[Tuple[str, str]]  # list of (variable_name, term_name)
    risk_value: float  # crisp consequent in [0,1]

    def fire_strength(self, fuzzified_inputs: Dict[str, Dict[str, float]]) -> float:
        # Use min (AND) t-norm
        strengths: List[float] = []
        for var_name, term_name in self.antecedents:
            strengths.append(fuzzified_inputs.get(var_name, {}).get(term_name, 0.0))
        if not strengths:
            return 0.0
        return float(min(strengths))


class NeuroFuzzyEngine:
    """Encapsulates fuzzy variables, rules, and inference/defuzzification."""

    def __init__(self) -> None:
        self.income = FuzzyVariable(
            name="income",
            terms={
                # INR scale (monthly): low≈25k, medium≈60k, high≈120k
                "low": FuzzyTerm("low", lambda x: gaussian(x, mean=25000, sigma=12000)),
                "medium": FuzzyTerm("medium", lambda x: gaussian(x, mean=60000, sigma=18000)),
                "high": FuzzyTerm("high", lambda x: gaussian(x, mean=120000, sigma=35000)),
            },
        )
        self.debt_ratio = FuzzyVariable(
            name="debt_ratio",
            terms={
                "low": FuzzyTerm("low", lambda x: gaussian(x, mean=0.15, sigma=0.10)),
                "medium": FuzzyTerm("medium", lambda x: gaussian(x, mean=0.35, sigma=0.10)),
                "high": FuzzyTerm("high", lambda x: gaussian(x, mean=0.65, sigma=0.15)),
            },
        )
        self.credit_score = FuzzyVariable(
            name="credit_score",
            terms={
                "bad": FuzzyTerm("bad", lambda x: gaussian(x, mean=500, sigma=80)),
                "fair": FuzzyTerm("fair", lambda x: gaussian(x, mean=650, sigma=70)),
                "good": FuzzyTerm("good", lambda x: gaussian(x, mean=780, sigma=60)),
            },
        )

        # 8+ rules with crisp consequents in [0,1]
        self.rules: List[FuzzyRule] = [
            FuzzyRule(
                "IF Income is Low AND DebtRatio is High AND CreditScore is Bad → HIGH risk",
                [("income", "low"), ("debt_ratio", "high"), ("credit_score", "bad")],
                0.9,
            ),
            FuzzyRule(
                "IF Income is Medium AND DebtRatio is Medium AND CreditScore is Fair → MEDIUM risk",
                [("income", "medium"), ("debt_ratio", "medium"), ("credit_score", "fair")],
                0.6,
            ),
            FuzzyRule(
                "IF Income is High AND DebtRatio is Low AND CreditScore is Good → LOW risk",
                [("income", "high"), ("debt_ratio", "low"), ("credit_score", "good")],
                0.2,
            ),
            FuzzyRule(
                "IF Income is Low AND CreditScore is Fair → HIGH risk",
                [("income", "low"), ("credit_score", "fair")],
                0.8,
            ),
            FuzzyRule(
                "IF Income is High AND DebtRatio is High → MED-HIGH risk",
                [("income", "high"), ("debt_ratio", "high")],
                0.7,
            ),
            FuzzyRule(
                "IF CreditScore is Good AND DebtRatio is Low → LOW risk",
                [("credit_score", "good"), ("debt_ratio", "low")],
                0.3,
            ),
            FuzzyRule(
                "IF Income is Medium AND CreditScore is Good → MEDIUM risk",
                [("income", "medium"), ("credit_score", "good")],
                0.5,
            ),
            FuzzyRule(
                "IF Income is Low AND DebtRatio is Medium → MED-HIGH risk",
                [("income", "low"), ("debt_ratio", "medium")],
                0.7,
            ),
            # A couple extra for stability
            FuzzyRule(
                "IF DebtRatio is High AND CreditScore is Fair → HIGH risk",
                [("debt_ratio", "high"), ("credit_score", "fair")],
                0.8,
            ),
            FuzzyRule(
                "IF Income is High AND CreditScore is Good → VERY LOW risk",
                [("income", "high"), ("credit_score", "good")],
                0.15,
            ),
        ]

    def fuzzify_all(self, inputs: Dict[str, float]) -> Dict[str, Dict[str, float]]:
        return {
            "income": self.income.fuzzify(inputs["income"]),
            "debt_ratio": self.debt_ratio.fuzzify(inputs["debt_ratio"]),
            "credit_score": self.credit_score.fuzzify(inputs["credit_score"]),
        }

    def infer(self, inputs: Dict[str, float]) -> Tuple[float, List[Tuple[str, float]], List[float]]:
        """
        Returns:
            risk_score_0_1: float in [0,1]
            fired_rules_sorted: list of (description, strength) for top rules
            activations: rule activation list in order of self.rules
        """
        fuzzified = self.fuzzify_all(inputs)
        strengths: List[float] = []
        weighted_sum = 0.0
        total_strength = 0.0
        rules_with_strength: List[Tuple[str, float]] = []

        for rule in self.rules:
            s = rule.fire_strength(fuzzified)
            strengths.append(s)
            if s > 0.0:
                weighted_sum += s * rule.risk_value
                total_strength += s
            rules_with_strength.append((rule.description, s))

        if total_strength == 0.0:
            risk_01 = 0.5  # neutral default
        else:
            risk_01 = weighted_sum / total_strength

        fired_sorted = sorted(rules_with_strength, key=lambda t: t[1], reverse=True)[:3]
        return float(risk_01), fired_sorted, strengths


def compute_risk(inputs: Dict[str, float]) -> Dict[str, object]:
    """
    Compute risk using fuzzy inference.
    Args:
        inputs: dict with keys age, income, loan_amount, debt_ratio, credit_score
    Returns:
        dict with keys:
            risk_score (0-100 int),
            fired_rules (list of dicts),
            rule_activations (list of floats),
            rule_descriptions (list of strings)
    """
    engine = NeuroFuzzyEngine()
    risk_01, fired, activations = engine.infer(inputs)
    result = {
        "risk_score": int(round(risk_01 * 100)),
        "fired_rules": [{"description": d, "strength": float(s)} for d, s in fired],
        "rule_activations": [float(a) for a in activations],
        "rule_descriptions": [r.description for r in engine.rules],
    }
    return result


