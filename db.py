"""MySQL storage for CreditWise predictions."""

import os
import pandas as pd
import streamlit as st

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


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
    return v.item() if hasattr(v, "item") else v


@st.cache_resource
def get_engine():

    # First try Railway environment variables
    host = os.getenv("MYSQLHOST")
    port = os.getenv("MYSQLPORT")
    user = os.getenv("MYSQLUSER")
    password = os.getenv("MYSQLPASSWORD")
    database = os.getenv("MYSQLDATABASE")

    # Fall back to local Streamlit secrets
    if not all([host, user, password, database]):
        s = st.secrets["mysql"]
        host = s["host"]
        port = s.get("port", 3306)
        user = s["user"]
        password = s["password"]
        database = s["database"]

    url = URL.create(
        "mysql+pymysql",
        username=user,
        password=password,
        host=host,
        port=int(port or 3306),
        database=database,
    )

    engine = create_engine(
        url,
        pool_pre_ping=True,
        pool_recycle=3600
    )

    with engine.begin() as conn:
        conn.execute(text(TABLE_DDL))

    return engine


def save_prediction(inputs, decision, confidence, prob_approved):
    """Save one prediction. Returns (ok, message)."""

    try:
        row = {k.lower(): _py(v) for k, v in inputs.items()}

        row.update(
            decision=decision,
            confidence=float(confidence),
            prob_approved=float(prob_approved)
        )

        cols = ", ".join(row)
        params = ", ".join(f":{k}" for k in row)

        with get_engine().begin() as conn:
            conn.execute(
                text(
                    f"INSERT INTO predictions ({cols}) "
                    f"VALUES ({params})"
                ),
                row
            )

        return True, "Saved to database"

    except Exception as e:
        return False, f"Could not save to database: {e}"


def load_history(limit=500):
    """Load recent predictions."""

    try:
        return pd.read_sql(
            text("SELECT * FROM predictions ORDER BY id DESC LIMIT :n"),
            get_engine(),
            params={"n": limit}
        )

    except Exception:
        return None
