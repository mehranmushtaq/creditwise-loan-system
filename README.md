# 💳 CreditWise — Loan Approval Intelligence

<div align="center">

[![Live Demo](https://img.shields.io/badge/🚀%20Live%20Demo-Railway-00e5ff?style=for-the-badge)](https://creditwise-loan-system-production.up.railway.app)
[![Python](https://img.shields.io/badge/Python-3.11+-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Core-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![MySQL](https://img.shields.io/badge/MySQL-Database-4479A1?style=for-the-badge&logo=mysql&logoColor=white)](https://www.mysql.com/)
[![Railway](https://img.shields.io/badge/Deployed%20on-Railway-0B0D0E?style=for-the-badge&logo=railway&logoColor=white)](https://railway.app/)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

**A full-stack Machine Learning application for credit risk assessment: Gaussian Naive Bayes, custom class balancing, an interactive Streamlit dashboard, and a MySQL database that stores every prediction.**

</div>

-----

## 📌 Overview

CreditWise is a complete ML-powered loan approval system built from scratch. It takes applicant financial data, processes it through a robust pipeline, and returns a real-time approval decision with model confidence, probability breakdown, and key factor analysis.

**New in v1.2:** the project is now **full-stack**. Every prediction is saved with all of its inputs to a **MySQL database**, shown in a live history table, and can be exported as CSV, so the data persists and can be reused later (analytics, retraining, auditing).

Built as a **1st year CSE student**: self-learned, no tutorials copy-pasted.

-----

## 🚀 Live Demo

👉 **[creditwise-loan-system-production.up.railway.app](https://creditwise-loan-system-production.up.railway.app)**

-----

## ✨ Features

| Feature                      | Description                                               |
|------------------------------|-----------------------------------------------------------|
| 💳 **Real-time Prediction**   | Instant loan approval/rejection with confidence %         |
| 🗄️ **MySQL Persistence**      | Every prediction and its inputs are saved automatically   |
| 🗂️ **Prediction History**     | Live table of saved predictions with approved/rejected counts |
| ⬇️ **CSV Export**             | Download all saved predictions in one click               |
| 📊 **Model Comparison**       | Naive Bayes vs Logistic Regression vs KNN                 |
| ⚖️ **Class Balancing**        | Custom oversampling for 70/30 imbalanced dataset          |
| 🔍 **Feature Correlations**   | Visual analysis of top predictors                         |
| 🎯 **Confusion Matrix**       | Full evaluation with TP/TN/FP/FN breakdown                |
| 📈 **Probability Charts**     | Plotly gauge + bar charts for confidence                  |
| 🌙 **Dark UI**                | Custom CSS dark theme with cyan accents                   |

-----

## 🏗️ Architecture

```
┌──────────────────────┐      ┌────────────────────┐      ┌──────────────────┐
│  Streamlit Frontend  │ ───▶️ │  ML Pipeline       │ ───▶️ │  MySQL Database  │
│  (forms, charts, UI) │      │  (scikit-learn)    │      │  (predictions)   │
└──────────────────────┘      └────────────────────┘      └──────────────────┘
          ▲                                                         │
          └──────────────── Prediction History ◀️────────────────────┘
```

-----

## 🧠 ML Pipeline

```
Raw Data (1,000 samples, 19 features)
        ↓
Null Handling (SimpleImputer)
        ↓
Label Encoding (Education, Target)
        ↓
One-Hot Encoding (6 categorical cols)
        ↓
Feature Engineering
  → DTI_Ratio² · Credit_Score² · log(Income)
        ↓
StandardScaler
        ↓
Oversampling (minority class balancing)
        ↓
Model Training (GaussianNB)
        ↓
Real-time Prediction + Confidence Score
        ↓
Saved to MySQL (inputs, decision, confidence)
```

-----

## 🗄️ Database

Predictions are stored in a `predictions` table. The app creates the database table automatically on first run.

| Column group        | Fields                                                                 |
|---------------------|------------------------------------------------------------------------|
| **Meta**            | `id`, `created_at`                                                     |
| **Financial**       | `applicant_income`, `coapplicant_income`, `loan_amount`, `loan_term`, `savings`, `collateral_value` |
| **Credit & Risk**   | `credit_score`, `dti_ratio`, `existing_loans`, `dependents`            |
| **Demographics**    | `age`, `gender`, `marital_status`, `education_level`                   |
| **Employment**      | `employment_status`, `employer_category`, `property_area`, `loan_purpose` |
| **Result**          | `decision`, `confidence`, `prob_approved`                              |

Database code lives in `db.py` (SQLAlchemy + PyMySQL). If the database is unreachable, the app keeps working and shows a warning instead of crashing.

-----

## 📊 Model Performance

| Model          | Accuracy       | Precision      | F1 Score       | Recall         |
|----------------|----------------|----------------|----------------|----------------|
| **Naive Bayes**| displayed live | displayed live | displayed live | displayed live |
| Logistic Reg.  | displayed live | displayed live | displayed live | displayed live |
| KNN            | displayed live | displayed live | displayed live | displayed live |

> *Metrics computed live on app. Toggle oversampling on/off to see the impact.*

-----

## 🔍 Top Predictors

```
Credit Score     ████████████████████  +0.451  (strongest positive)
DTI Ratio        ████████████████████  -0.445  (strongest negative)
Applicant Income ████████░░░░░░░░░░░░  +0.120
Employer MNC     ████░░░░░░░░░░░░░░░░  +0.069
Loan Amount      ████████░░░░░░░░░░░░  -0.126
```

-----

## 🛠️ Tech Stack

```python
language    = "Python 3.11+"
ml          = ["scikit-learn", "pandas", "numpy"]
frontend    = ["Streamlit", "Plotly", "Custom CSS (dark theme)"]
database    = ["MySQL", "SQLAlchemy", "PyMySQL"]
deployment  = "Railway (app + managed MySQL)"
balancing   = "Custom oversampling (no imblearn)"
```

-----

## 📁 Repository Structure

```
creditwise-loan-system/
│
├── app.py                  # Main Streamlit app (UI + ML + history)
├── db.py                   # MySQL connection, save & load functions
├── requirements.txt        # Dependencies
└── README.md               # You are here
```

-----

## 🚀 Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/mehranmushtaq/creditwise-loan-system.git
cd creditwise-loan-system

# 2. Install dependencies
pip install -r requirements.txt
```

**3. Set up MySQL** (install MySQL locally, or use any hosted MySQL) and create `.streamlit/secrets.toml`:

```toml
[mysql]
host = "127.0.0.1"
port = 3306
user = "root"
password = "your-password"
database = "creditwise"
```

> ⚠️ Never commit `secrets.toml`. Add `.streamlit/secrets.toml` to `.gitignore`.

```bash
# 4. Run the app
python -m streamlit run app.py
```

The `creditwise` database and `predictions` table are created automatically on the first run.

-----

## ☁️ Deployment (Railway)

1. Create a Railway project and add a **MySQL** service.
2. Deploy this repo as a service from GitHub.
3. In the app service, add these variables, referencing the MySQL service:

```
MYSQLHOST      = ${{MySQL.MYSQLHOST}}
MYSQLPORT      = ${{MySQL.MYSQLPORT}}
MYSQLUSER      = ${{MySQL.MYSQLUSER}}
MYSQLPASSWORD  = ${{MySQL.MYSQLPASSWORD}}
MYSQLDATABASE  = ${{MySQL.MYSQLDATABASE}}
```

4. Generate a public domain under **Settings → Networking**. Railway redeploys on every push to `main`.

The app uses these environment variables when present, and falls back to `.streamlit/secrets.toml` locally.

-----

## 📦 Requirements

```
streamlit>=1.32.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.4.0
plotly>=5.18.0
sqlalchemy>=2.0.0
pymysql>=1.1.0
```

-----

## 🗂️ Input Features

**Financial:** Applicant Income, Co-applicant Income, Loan Amount, Loan Term, Savings, Collateral Value

**Credit & Risk:** Credit Score, DTI Ratio, Existing Loans, Dependents

**Demographics:** Age, Gender, Marital Status, Education Level

**Employment:** Employment Status, Employer Category, Property Area, Loan Purpose

-----

## 🔮 Roadmap

- [ ] Retrain the model periodically using saved predictions
- [ ] Add user login and per-user history
- [ ] Analytics dashboard (approval rate over time)
- [ ] Model versioning and drift monitoring

-----

## 👨‍💻 Author

**Mehran Mushtaq**

- 🎓 1st Year CSE Student
- 🔥 Self-learned ML & Deep Learning
- 📍 Kashmir, India
- 🐙 [GitHub](https://github.com/mehranmushtaq)
- 💻 [LeetCode](https://leetcode.com/u/mehraan1/)

-----

## 🔗 Related Projects

- [Deep Learning — ANN/CNN with PyTorch](https://github.com/mehranmushtaq/deep-learning)
- [Machine Learning from Scratch & Sklearn](https://github.com/mehranmushtaq/Machine-Learning-with-scikit-learn-and-from-scratch)
- [Exploratory Data Analysis](https://github.com/mehranmushtaq/exploratory-data-analysis)

-----

⭐ **Star this repo if you find it helpful!**
