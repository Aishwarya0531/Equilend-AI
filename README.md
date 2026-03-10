# ⚖️ EquiLend AI — Uncertainty-Aware Credit Risk Governance System

[![Live Demo](https://img.shields.io/badge/🤗%20Hugging%20Face-Live%20Demo-blue)](https://huggingface.co/spaces/aishwarya0531/Equilend-order_to_model_uncertainty)
[![Python](https://img.shields.io/badge/Python-3.11-green)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange)](https://xgboost.readthedocs.io)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple)](https://shap.readthedocs.io)

> **"I didn't build a loan predictor. I built an uncertainty-aware credit risk governance system that combines XGBoost with SHAP explainability and a reject option framework — because when the model isn't confident, it refuses to make an automated decision and escalates to human review. That's exactly what the EU AI Act requires for high-risk AI systems."**

---

## 🚀 Live Demo

👉 **[Try it live on Hugging Face](https://huggingface.co/spaces/aishwarya0531/Equilend-order_to_model_uncertainty)**

---

## 🎯 What Makes This Different

Most loan prediction projects do this:
```
Logistic Regression → predict 0 or 1 → accuracy 85% → done
```

**EquiLend AI does this:**

| Feature | Beginner Projects | EquiLend AI |
|---|---|---|
| Model | Logistic Regression | XGBoost + Optuna HPO |
| Uncertainty | Ignored | Reject Option Framework |
| Explainability | None | SHAP TreeExplainer |
| Fairness | Never checked | ECOA 80% Rule Audit |
| Calibration | Never measured | Brier Score + Reliability Diagram |
| Counterfactuals | Never heard of | "Change DTI to 28% → APPROVED" |
| Deployment | Jupyter Notebook | Cloud-deployed Streamlit App |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                   EquiLend AI                        │
│                                                     │
│  data_ingestion.py  →  cleaning_preprocessing.py    │
│         ↓                                           │
│  training_testing.py  (XGBoost + Optuna)            │
│         ↓                                           │
│  explainability_pcs.py  (SHAP TreeExplainer)        │
│         ↓                                           │
│  evaluation_report.py  (AUC, F1, Confusion Matrix)  │
│         ↓                                           │
│  deployment_model.py  (Streamlit 4-Tab App)         │
└─────────────────────────────────────────────────────┘
```

---

## ✨ Key Features

### 🎯 Reject Option Framework
When P(default) ∈ [0.40, 0.60] → **AUDIT** (escalate to human)
The model knows when it doesn't know — critical for responsible AI deployment.

### 🔍 SHAP Explainability
Every single decision is explained. The top risk drivers and protective factors are shown in plain English — legally required under GDPR Article 22 and the EU AI Act.

### 🔮 Counterfactual Explanations
When declined, the app calculates the **minimum changes** needed to get approved:
- *"Reduce your DTI from 42% → 30% to get approved"*
- *"Improve your FICO from 620 → 660 to get approved"*

### ⚖️ Fairness & Bias Audit
- Disparate impact analysis across income groups (Low/Middle/High)
- Credit grade fairness (A through E)
- **80% Rule compliance check** (ECOA / Fair Lending standards)
- Auto-flags groups that require regulatory review

### 📐 Calibration Analysis
- Brier Score measurement
- Reliability diagram (does 60% predicted = 60% actual?)
- Score separation histogram
- Calibration verdict with recommendations

### 👥 Dual View Architecture
- **Customer View** — friendly language, gauge meter, improvement tips
- **Bank Officer View** — technical SHAP breakdown, audit narrative, downloadable report

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| ML Model | XGBoost 2.0 |
| Hyperparameter Search | Optuna (30 trials) |
| Explainability | SHAP TreeExplainer |
| Frontend | Streamlit |
| Data Processing | Pandas, NumPy, Scikit-learn |
| Visualisation | Matplotlib, Seaborn |
| Deployment | Hugging Face Spaces |

---

## 📊 Dataset

- **Source:** LendingClub Loan Data (2007–2018)
- **Size:** 220,898 loans (sampled from 2.2M)
- **Features:** 100 engineered features
- **Default Rate:** 20.04%
- **Train/Test Split:** 176,718 / 44,180

---

## 🚀 Run Locally

```bash
git clone https://github.com/Aishwarya0531/Equilend-AI.git
cd Equilend-AI
pip install -r requirements.txt
streamlit run deployment_model.py
```

---

## 📁 Project Structure

```
Equilend-AI/
├── data_ingestion.py          # Chunked data loading (2.2M → 220K rows)
├── cleaning_preprocessing.py  # Iterative imputation, feature engineering
├── training_testing.py        # XGBoost + Optuna + reject option framework
├── explainability_pcs.py      # SHAP global + local explanations
├── evaluation_report.py       # AUC, F1, confusion matrix, KS statistic
├── deployment_model.py        # Full Streamlit app (4 tabs)
├── models/                    # Saved model artifacts
│   └── X_test_sample.csv
└── requirements.txt
```

---

## 🧠 Why This Matters

This project is aligned with real-world financial AI regulation:

- **EU AI Act (2024)** — High-risk AI systems must have human oversight. EquiLend AI's reject option framework ensures uncertain decisions are escalated to humans.
- **GDPR Article 22** — Individuals have the right to explanation for automated decisions. EquiLend AI provides SHAP explanations for every decision.
- **ECOA / Fair Lending** — Credit decisions must not discriminate. EquiLend AI audits for disparate impact using the 80% rule.

---

## 👩‍💻 Author

**Aishwarya Nitin Sonawane**
[GitHub](https://github.com/Aishwarya0531) · [Hugging Face](https://huggingface.co/aishwarya0531)