from __future__ import annotations
from typing import Dict, Any
from django.shortcuts import render, redirect
from django.urls import reverse
from django.contrib import messages
from .forms import ApplicantForm
from .fuzzy_engine import compute_risk
from .neuro_module import predict_with_neuro_layer, train_model
from .models import EvaluationLog
import numpy as np


def home(request):
    form = ApplicantForm()
    return render(request, "evaluator/home.html", {"form": form})


def result(request):
    if request.method != "POST":
        return redirect(reverse("home"))

    form = ApplicantForm(request.POST)
    if not form.is_valid():
        return render(request, "evaluator/home.html", {"form": form})

    cleaned = form.cleaned_data
    inputs = {
        "age": float(cleaned["age"]),
        "income": float(cleaned["income"]),
        "loan_amount": float(cleaned["loan_amount"]),
        "debt_ratio": float(cleaned["debt_ratio"]),
        "credit_score": float(cleaned["credit_score"]),
    }

    fuzzy_out = compute_risk(inputs)
    fuzzy_score = int(fuzzy_out["risk_score"])
    rule_activations = fuzzy_out["rule_activations"]
    rule_descriptions = fuzzy_out["rule_descriptions"]

    neuro_score = None
    neuro_pred_01 = predict_with_neuro_layer(rule_activations)
    if neuro_pred_01 is not None:
        neuro_score = int(round(neuro_pred_01 * 100))

    EvaluationLog.objects.create(
        age=inputs["age"],
        income=inputs["income"],
        loan_amount=inputs["loan_amount"],
        debt_ratio=inputs["debt_ratio"],
        credit_score=inputs["credit_score"],
        fuzzy_risk=fuzzy_score,
        neuro_risk=neuro_score,
    )

    # Chart data
    chart_labels = [f"R{i+1}" for i in range(len(rule_descriptions))]
    chart_values = [float(a) for a in rule_activations]

    context: Dict[str, Any] = {
        "fuzzy_score": fuzzy_score,
        "neuro_score": neuro_score,
        "fired_rules": fuzzy_out["fired_rules"],
        "chart_labels": chart_labels,
        "chart_values": chart_values,
        "form_again": ApplicantForm(initial=cleaned),
    }
    return render(request, "evaluator/result.html", context)


def train(request):
    """
    Simple demo training endpoint:
    - Generates random inputs
    - Uses fuzzy engine as teacher signal with some noise
    - Trains neuro layer and saves model
    """
    # Simulate a small dataset
    num_samples = 200
    from .fuzzy_engine import NeuroFuzzyEngine

    engine = NeuroFuzzyEngine()
    X_list = []
    y_list = []
    rng = np.random.default_rng(42)
    for _ in range(num_samples):
        income = float(rng.uniform(500, 12000))
        debt_ratio = float(np.clip(rng.uniform(0, 1), 0, 1))
        credit_score = float(np.clip(rng.normal(680, 80), 300, 850))
        synthetic = {"age": 35.0, "income": income, "loan_amount": 10000.0, "debt_ratio": debt_ratio, "credit_score": credit_score}
        risk_01, _, activations = engine.infer(synthetic)
        # Add slight noise to the target for realism
        target = float(np.clip(risk_01 + rng.normal(0, 0.03), 0.0, 1.0))
        X_list.append(activations)
        y_list.append(target)

    X = np.asarray(X_list, dtype=np.float32)
    y = np.asarray(y_list, dtype=np.float32)

    path = train_model(X, y)
    if path is None:
        messages.error(request, "PyTorch not available. Could not train neuro layer.")
    else:
        messages.success(request, f"Neuro layer trained and saved to {path}.")
    return redirect(reverse("home"))


