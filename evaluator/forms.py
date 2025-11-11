from django import forms


class ApplicantForm(forms.Form):
    age = forms.FloatField(
        label="Age (years)",
        min_value=18,
        max_value=100,
        required=True,
        widget=forms.NumberInput(attrs={"class": "form-control", "step": "1"}),
    )
    income = forms.FloatField(
        label="Monthly Income (INR)",
        min_value=0,
        required=True,
        widget=forms.NumberInput(attrs={"class": "form-control", "step": "0.01"}),
        help_text="Gross monthly income in INR.",
    )
    loan_amount = forms.FloatField(
        label="Loan Amount (INR)",
        min_value=0,
        required=True,
        widget=forms.NumberInput(attrs={"class": "form-control", "step": "0.01"}),
    )
    debt_ratio = forms.FloatField(
        label="Debt Ratio (0 to 1)",
        min_value=0.0,
        max_value=1.0,
        required=True,
        widget=forms.NumberInput(attrs={"class": "form-control", "step": "0.01"}),
        help_text="Monthly debt payments divided by monthly income.",
    )
    credit_score = forms.FloatField(
        label="Credit Score (300-850)",
        min_value=300,
        max_value=850,
        required=True,
        widget=forms.NumberInput(attrs={"class": "form-control", "step": "1"}),
    )


