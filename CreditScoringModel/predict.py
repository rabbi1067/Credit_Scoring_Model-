from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).parent / "models" / "credit_model.joblib"


def predict(applicants, model_path=MODEL_PATH):
    """Score a list of applicant dictionaries."""
    bundle = joblib.load(model_path)
    frame = pd.DataFrame(applicants)
    if frame.empty:
        raise ValueError("No applicants provided")

    # Derived from loan amount and income, so callers do not need to supply it
    required = [c for c in bundle["columns"] if c != "loan_percent_income"]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing fields: {sorted(missing)}")

    for column, allowed in bundle["categories"].items():
        unknown = set(frame[column]) - set(allowed)
        if unknown:
            raise ValueError(f"Unknown value in {column}: {unknown}. Allowed: {allowed}")

    numeric = [c for c in required if c not in bundle["categories"]]
    frame[numeric] = frame[numeric].apply(pd.to_numeric)

    optional = ["person_emp_length", "loan_int_rate"]
    if frame[[c for c in numeric if c not in optional]].isna().any().any():
        raise ValueError(f"Only these numeric fields may be empty: {optional}")

    checks = {
        "person_age must be 18-100": frame["person_age"].between(18, 100),
        "person_income must be positive": frame["person_income"] > 0,
        "loan_amnt must be positive": frame["loan_amnt"] > 0,
        "loan_int_rate must be 0-100": frame["loan_int_rate"].isna()
                                        | frame["loan_int_rate"].between(0, 100),
        "person_emp_length is not possible for this age": frame["person_emp_length"].isna()
            | ((frame["person_emp_length"] >= 0)
               & (frame["person_emp_length"] <= frame["person_age"] - 14)),
        "cb_person_cred_hist_length is not possible for this age":
            frame["cb_person_cred_hist_length"].between(0, frame["person_age"]),
    }
    for message, valid in checks.items():
        if not valid.all():
            raise ValueError(message)

    frame["loan_percent_income"] = frame["loan_amnt"] / frame["person_income"]
    proba = bundle["model"].predict_proba(frame[bundle["columns"]])[:, 1]
    return pd.DataFrame({
        "default_probability": proba.round(4),
        "decision": ["High risk" if p >= bundle["threshold"] else "Low risk" for p in proba],
    })


if __name__ == "__main__":
    example = {"person_age": 29, "person_income": 58000, "person_home_ownership": "RENT",
               "person_emp_length": 4, "loan_intent": "EDUCATION", "loan_grade": "B",
               "loan_amnt": 9000, "loan_int_rate": 11.2,
               "cb_person_default_on_file": "N", "cb_person_cred_hist_length": 6}
    print(predict([example]))
