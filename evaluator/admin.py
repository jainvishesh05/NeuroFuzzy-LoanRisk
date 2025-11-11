from django.contrib import admin
from .models import EvaluationLog


@admin.register(EvaluationLog)
class EvaluationLogAdmin(admin.ModelAdmin):
    list_display = ("created_at", "income", "debt_ratio", "credit_score", "fuzzy_risk", "neuro_risk")
    list_filter = ("created_at",)
    search_fields = ("income", "debt_ratio", "credit_score")


