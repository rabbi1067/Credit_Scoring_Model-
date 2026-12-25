import numpy as np


def add_features(frame):
    frame = frame.copy()
    income = frame["person_income"].clip(lower=1)
    # The stored ratio is inconsistent in some rows, so it is recomputed
    frame["loan_percent_income"] = frame["loan_amnt"] / income
    frame["log_income"] = np.log1p(income)
    if "loan_int_rate" in frame:
        frame["interest_to_income"] = frame["loan_amnt"] * frame["loan_int_rate"] / 100 / income
    frame["employment_to_age"] = frame["person_emp_length"] / frame["person_age"]
    frame["credit_history_to_age"] = frame["cb_person_cred_hist_length"] / frame["person_age"]
    return frame
