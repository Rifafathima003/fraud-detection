# 💳 Credit Card Fraud Detection

> **Weintern Data Science Internship — Week 3 Task**  
> Machine Learning Models & Predictive Analytics

A complete machine learning pipeline to detect fraudulent credit card transactions using classification models, SMOTE oversampling, and comprehensive evaluation metrics.

---

## 📌 Problem Statement

Credit card fraud causes billions in losses every year. The core challenge is that fraud cases are **extremely rare** compared to normal transactions (typically ~2% of all data), making this a classic **imbalanced classification problem**.

This project builds and compares two ML models to identify fraudulent transactions with high recall — because missing a real fraud is far more costly than a false alarm.

---

## 📂 Project Structure

```
credit-card-fraud-detection/
│
├── fraud_detection.py       # Main ML pipeline script
├── creditcard.csv     # Dataset (synthetic, mirrors Kaggle structure)
├── requirements.txt         # Python dependencies
├── fraud_detection_results.png  # Output visualizations (auto-generated)
└── README.md
```

---

## 📊 Dataset

The dataset (`creditcard.csv`) contains **10,200 transactions** with the following features:

| Column | Description |
|--------|-------------|
| `V1–V10` | PCA-transformed features (anonymized) |
| `Time` | Seconds elapsed since first transaction |
| `Amount` | Transaction amount |
| `Class` | Target: `0` = Normal, `1` = Fraud |

**Class Distribution:**
- Normal transactions: 10,000 (98%)
- Fraudulent transactions: 200 (2%)

> 💡 To use the real dataset, download it from [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and replace `creditcard.csv`. The script works as-is.

---

## ⚙️ Pipeline Overview

```
Load Data → EDA → Preprocessing → SMOTE → Train Models → Evaluate → Visualize
```

### Steps in Detail

1. **Exploratory Data Analysis** — shape, class distribution, missing values, amount stats
2. **Preprocessing** — StandardScaler on `Amount` and `Time`; stratified train/test split (80/20)
3. **Handling Imbalance** — SMOTE (Synthetic Minority Oversampling Technique) to balance training set
4. **Model Training** — Logistic Regression and Random Forest Classifier
5. **Evaluation** — Accuracy, Precision, Recall, F1-Score, ROC-AUC
6. **Visualization** — 9-panel chart saved as `fraud_detection_results.png`

---

## 🤖 Models Used

| Model | Why |
|-------|-----|
| **Logistic Regression** | Fast, interpretable baseline for binary classification |
| **Random Forest** | Ensemble method, handles non-linearity, gives feature importance |

---

## 📈 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **Recall** ⭐ | Most important — measures how many actual frauds we caught |
| Precision | Of predicted frauds, how many were real |
| F1-Score | Harmonic mean of precision and recall |
| ROC-AUC | Overall model discrimination ability |
| Accuracy | Overall correctness (less useful for imbalanced data) |

> ⚠️ **Why Recall matters most:** A missed fraud (False Negative) is far more damaging than a false alarm (False Positive).

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- pip

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/credit-card-fraud-detection.git
cd credit-card-fraud-detection

# 2. (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the pipeline
python fraud_detection.py
```

### Output
- Results printed to terminal (metrics for both models)
- `fraud_detection_results.png` saved in the project folder

---

## 📉 Visualizations Generated

The script automatically generates a 9-panel figure including:

- Class distribution (before & after SMOTE)
- Transaction amount distribution by class
- Confusion matrices for both models
- ROC Curve comparison
- Precision-Recall Curve
- Feature Importance (Random Forest)
- Side-by-side model metrics comparison

---

## 🛠 Tech Stack

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Pandas-Data-lightblue?logo=pandas)
![NumPy](https://img.shields.io/badge/NumPy-Arrays-blue?logo=numpy)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Plots-green)
![Seaborn](https://img.shields.io/badge/Seaborn-Visualization-teal)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-SMOTE-red)

---

## 🔑 Key Concepts Covered

- Binary classification on imbalanced data
- SMOTE oversampling technique
- Logistic Regression vs Random Forest comparison
- Confusion matrix interpretation
- ROC-AUC and Precision-Recall curves
- Feature importance analysis

---

## 📝 Internship Context

**Organization:** Weintern  
**Program:** Data Science Internship  
**Week:** 3 — Machine Learning Models & Predictive Analytics  
**Task:** Credit Card Fraud Detection  

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
