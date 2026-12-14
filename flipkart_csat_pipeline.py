"""
Flipkart Customer Service Satisfaction (CSAT) Prediction - Production ML Pipeline
GitHub Repository: https://github.com/krishnapriyav156-bot/AI-ML-INTERN-PROJECT-2
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
import joblib

from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)


def load_and_prepare_data(filepath: str = "Customer_support_data.csv") -> pd.DataFrame:
    """Load Flipkart customer support dataset, sort chronologically, and engineer leakage-free features."""
    df = pd.read_csv(filepath)

    df["issue_reported_dt"] = pd.to_datetime(df["Issue_reported at"], format="%d/%m/%Y %H:%M")
    df["issue_responded_dt"] = pd.to_datetime(df["issue_responded"], format="%d/%m/%Y %H:%M")
    df["survey_date_dt"] = pd.to_datetime(df["Survey_response_Date"], format="%d-%b-%y")

    # Strict chronological sorting by issue report timestamp
    df = df.sort_values("issue_reported_dt").reset_index(drop=True)

    # Turnaround time & anomaly indicator
    raw_rt = (df["issue_responded_dt"] - df["issue_reported_dt"]).dt.total_seconds() / 60.0
    df["is_negative_rt"] = (raw_rt < 0).astype(int)
    df["response_time_mins"] = raw_rt.clip(lower=0)
    df["log_response_time"] = np.log1p(df["response_time_mins"])

    # Calendar & survey delay features
    df["reported_hour"] = df["issue_reported_dt"].dt.hour
    df["reported_dayofweek"] = df["issue_reported_dt"].dt.dayofweek
    df["is_weekend"] = (df["reported_dayofweek"] >= 5).astype(int)
    df["survey_delay_days"] = (df["survey_date_dt"] - df["issue_reported_dt"].dt.normalize()).dt.days.clip(lower=0)

    # Text & sparse indicator features
    df["has_remarks"] = df["Customer Remarks"].notnull().astype(int)
    df["remarks_clean"] = df["Customer Remarks"].fillna("").astype(str)
    df["remarks_length"] = df["remarks_clean"].str.len()
    df["remarks_word_count"] = df["remarks_clean"].str.split().str.len()

    df["has_order_id"] = df["Order_id"].notnull().astype(int)
    df["has_item_price"] = df["Item_price"].notnull().astype(int)
    df["log_item_price"] = np.log1p(df["Item_price"].fillna(0).clip(lower=0))
    df["Product_category_filled"] = df["Product_category"].fillna("Unknown")

    # Past-only lag feature for Naive Persistence Baseline
    df["prev_csat"] = df["CSAT Score"].shift(1).fillna(5).astype(int)
    return df


def run_hypothesis_tests(df: pd.DataFrame) -> None:
    """Execute statistical hypothesis tests on response time, channel, and agent tenure."""
    print("\n--- STATISTICAL HYPOTHESIS TESTING ---")

    groups_rt = [df[df["CSAT Score"] == s]["response_time_mins"] for s in [1, 2, 3, 4, 5]]
    kw_stat, kw_p = stats.kruskal(*groups_rt)
    print(f"H1 (Kruskal-Wallis Response Time vs CSAT): H = {kw_stat:.2f}, p = {kw_p:.4e}")

    ct_chan = pd.crosstab(df["channel_name"], df["CSAT Score"])
    chi2_c, p_c, dof_c, _ = stats.chi2_contingency(ct_chan)
    print(f"H2 (Chi-Square Channel vs CSAT): chi2 = {chi2_c:.2f}, dof = {dof_c}, p = {p_c:.4e}")

    ct_ten = pd.crosstab(df["Tenure Bucket"], df["CSAT Score"])
    chi2_t, p_t, dof_t, _ = stats.chi2_contingency(ct_ten)
    print(f"H3 (Chi-Square Tenure Bucket vs CSAT): chi2 = {chi2_t:.2f}, dof = {dof_t}, p = {p_t:.4e}")


def evaluate_classifier(name: str, y_true, y_pred, y_proba=None) -> dict:
    """Compute multi-class classification metrics."""
    acc = accuracy_score(y_true, y_pred)
    w_prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    w_rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    w_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    m_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    auc = roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted") if y_proba is not None else np.nan
    return {
        "Model": name,
        "Accuracy (%)": round(acc * 100, 2),
        "Weighted Precision": round(w_prec, 4),
        "Weighted Recall": round(w_rec, 4),
        "Weighted F1": round(w_f1, 4),
        "Macro F1": round(m_f1, 4),
        "Weighted ROC-AUC": round(auc, 4) if not np.isnan(auc) else "N/A",
    }


def train_and_evaluate(df: pd.DataFrame) -> None:
    """Train and evaluate foregrounded baselines and ML classifiers under chronological TimeSeriesSplit."""
    os.makedirs("models", exist_ok=True)

    split_idx = int(len(df) * 0.80)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    cat_cols = ["channel_name", "category", "Sub-category", "Product_category_filled", "Tenure Bucket", "Agent Shift", "Manager"]
    num_cols = [
        "response_time_mins", "log_response_time", "is_negative_rt",
        "reported_hour", "reported_dayofweek", "is_weekend", "survey_delay_days",
        "has_remarks", "remarks_length", "remarks_word_count",
        "has_order_id", "has_item_price", "log_item_price"
    ]
    text_col = "remarks_clean"
    features = cat_cols + num_cols + [text_col]

    X_train, y_train = train_df[features], train_df["CSAT Score"]
    X_test, y_test = test_df[features], test_df["CSAT Score"]

    results = []
    results.append(evaluate_classifier("Naive Persistence Baseline (y_t = y_t-1)", y_test, test_df["prev_csat"].values))

    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    results.append(evaluate_classifier("Majority-Class Baseline (Dummy)", y_test, dummy.predict(X_test), dummy.predict_proba(X_test)))

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=25), cat_cols),
            ("txt", TfidfVectorizer(max_features=120, ngram_range=(1, 2), stop_words="english"), text_col),
        ],
        remainder="drop",
    )

    X_train_tr = preprocessor.fit_transform(X_train)
    X_test_tr = preprocessor.transform(X_test)
    tscv = TimeSeriesSplit(n_splits=3)

    lr_grid = GridSearchCV(
        LogisticRegression(max_iter=250, random_state=42),
        {"C": [0.01, 0.05]},
        cv=tscv,
        scoring="f1_weighted",
    ).fit(X_train_tr, y_train)
    best_lr = lr_grid.best_estimator_
    results.append(evaluate_classifier(f"Logistic Regression (C={lr_grid.best_params_['C']})", y_test, best_lr.predict(X_test_tr), best_lr.predict_proba(X_test_tr)))

    et_grid = GridSearchCV(
        ExtraTreesClassifier(random_state=42, n_jobs=1),
        {"n_estimators": [50], "max_depth": [12, 18], "min_samples_leaf": [5]},
        cv=tscv,
        scoring="f1_weighted",
    ).fit(X_train_tr, y_train)
    best_et = et_grid.best_estimator_
    results.append(evaluate_classifier(f"Extra Trees (depth={et_grid.best_params_['max_depth']})", y_test, best_et.predict(X_test_tr), best_et.predict_proba(X_test_tr)))

    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=1),
        {"n_estimators": [50], "max_depth": [12, 18], "min_samples_leaf": [5]},
        cv=tscv,
        scoring="f1_weighted",
    ).fit(X_train_tr, y_train)
    best_rf = rf_grid.best_estimator_
    results.append(evaluate_classifier(f"Random Forest (depth={rf_grid.best_params_['max_depth']})", y_test, best_rf.predict(X_test_tr), best_rf.predict_proba(X_test_tr)))

    res_df = pd.DataFrame(results)
    print("\n--- OUT-OF-TIME CLASSIFICATION SUMMARY ---")
    print(res_df.to_string(index=False))

    final_pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", best_rf)])
    joblib.dump(final_pipeline, "models/best_flipkart_csat_pipeline.joblib")
    print("\nSaved models/best_flipkart_csat_pipeline.joblib successfully.")


if __name__ == "__main__":
    data = load_and_prepare_data()
    print(f"Loaded dataset: {data.shape[0]:,} rows, {data.shape[1]} columns")
    run_hypothesis_tests(data)
    train_and_evaluate(data)
