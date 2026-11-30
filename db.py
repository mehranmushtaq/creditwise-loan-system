"""MySQL storage for CreditWise predictions.

Reads credentials from .streamlit/secrets.toml, creates the database and
table automatically on first run, and never crashes the app if MySQL is down.
"""
import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, text
from urllib.parse import quote_plus

TABLE_DDL = """
CREATE TABLE IF NOT EXISTS predictions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    applicant_income DOUBLE,
    coapplicant_income DOUBLE,
    age INT,
    dependents INT,
    credit_score INT,
    existing_loans INT,
    dti_ratio DOUBLE,
    savings DOUBLE,
    collateral_value DOUBLE,
    loan_amount DOUBLE,
    loan_term INT,
    education_level VARCHAR(30),
    employment_status VARCHAR(30),
    marital_status VARCHAR(30),
    loan_purpose VARCHAR(30),
    property_area VARCHAR(30),
    gender VARCHAR(20),
    employer_category VARCHAR(30),
    decision VARCHAR(10),
    confidence DOUBLE,
    prob_approved DOUBLE
)
"""


def _py(v):
    """Convert numpy types to plain Python so the driver accepts them."""
    return v.item() if hasattr(v, "item") else v


@st.cache_resource
def get_engine():
    s = st.secrets["mysql"]
    pw = quote_plus(str(s["password"]))
    base = f"mysql+pymysql://{s['user']}:{pw}@{s['host']}:{int(s.get('port', 3306))}"
    try:  # may be refused on hosted databases; the DB then must already exist
        with create_engine(base).begin() as conn:
            conn.execute(text(f"CREATE DATABASE IF NOT EXISTS `{s['database']}`"))
    except Exception:
        pass
    engine = create_engine(f"{base}/{s['database']}", pool_pre_ping=True)
    with engine.begin() as conn:
        conn.execute(text(TABLE_DDL))
    return engine


def save_prediction(inputs, decision, confidence, prob_approved):
    """Save one prediction. Returns (ok, message)."""
    try:
        row = {k.lower(): _py(v) for k, v in inputs.items()}
        row.update(decision=decision, confidence=float(confidence),
                   prob_approved=float(prob_approved))
        cols = ", ".join(row)
        params = ", ".join(f":{k}" for k in row)
        with get_engine().begin() as conn:
            conn.execute(text(f"INSERT INTO predictions ({cols}) VALUES ({params})"), row)
        return True, "Saved to database"
    except Exception as e:
        return False, f"Could not save to database: {e}"


def load_history(limit=500):
    """Return recent predictions as a DataFrame, or None if the DB is unreachable."""
    try:
        return pd.read_sql(
            text("SELECT * FROM predictions ORDER BY id DESC LIMIT :n"),
            get_engine(), params={"n": limit},
        )
    except Exception:
        return None
