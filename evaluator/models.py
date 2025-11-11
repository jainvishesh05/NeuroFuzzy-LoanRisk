from django.db import models


class EvaluationLog(models.Model):
    created_at = models.DateTimeField(auto_now_add=True)
    age = models.FloatField()
    income = models.FloatField()
    loan_amount = models.FloatField()
    debt_ratio = models.FloatField()
    credit_score = models.FloatField()
    fuzzy_risk = models.IntegerField()  # 0-100
    neuro_risk = models.IntegerField(null=True, blank=True)  # 0-100 if available

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"Eval {self.id} - {self.created_at:%Y-%m-%d %H:%M:%S}"


