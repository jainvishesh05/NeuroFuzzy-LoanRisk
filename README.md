# Neuro-Fuzzy Loan Risk Evaluator

A Django-based web app that predicts loan risk using a fuzzy inference engine and an optional neural (PyTorch) layer for adaptive tuning.

## Features
- Input applicant details: Age, Monthly Income, Loan Amount, Debt Ratio, Credit Score
- Fuzzy inference with Gaussian membership functions and ~10 rules
- Defuzzification via weighted average
- Optional PyTorch model to learn rule weightings
- Result page shows risk score, top fired rules, and a chart of rule activations
- Bootstrap 5 styling

## Quickstart

1) Create and activate a virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows PowerShell
```

2) Install dependencies
```bash
pip install -r requirements.txt
```

3) Apply migrations
```bash
python manage.py migrate
```

4) Run the server
```bash
python manage.py runserver
```
Open http://127.0.0.1:8000/

## Train the Neuro Layer (optional)
Visit `/train/` to train a small MLP on simulated data. If PyTorch is installed, this will produce `evaluator/model.pth`. After training, submitting the form will also show the neuro-based score.

## Project Structure
```
LoanRisk/
 ├── manage.py
 ├── LoanRisk/
 │   ├── settings.py
 │   ├── urls.py
 │   ├── wsgi.py
 ├── evaluator/
 │   ├── forms.py
 │   ├── fuzzy_engine.py
 │   ├── neuro_module.py
 │   ├── models.py
 │   ├── urls.py
 │   ├── views.py
 │   ├── templates/
 │   │   └── evaluator/
 │   │       ├── home.html
 │   │       ├── result.html
 │   └── static/
 │       └── evaluator/
 │           └── styles.css
 ├── requirements.txt
 └── README.md
```

## Notes
- The fuzzy rules and membership parameters are illustrative and can be tuned.
- The app logs each evaluation to SQLite via `EvaluationLog`.
- For production, set `DEBUG=False` and a secure `DJANGO_SECRET_KEY`.


