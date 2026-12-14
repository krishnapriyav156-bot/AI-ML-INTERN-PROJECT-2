# Flipkart Customer Service Satisfaction (CSAT) Prediction

## Project Overview
This project predicts customer satisfaction ratings (`CSAT Score` 1–5) across **85,907 Flipkart customer support interactions** using operational metadata, response turnaround times, agent hierarchy/tenure, and TF-IDF customer remark features. All models are validated using a **leakage-free chronological 80/20 split** and **`TimeSeriesSplit`** cross-validation, foregrounding both a **Naive Persistence Baseline** and a **Majority-Class Dummy Baseline**.

## Repository Files
- `Flipkart_CSAT_Prediction.ipynb` — Executed Jupyter notebook with saved EDA charts, hypothesis tests, chronological modeling, confusion matrix, and feature importance outputs.
- `flipkart_csat_pipeline.py` — Standalone modular Python pipeline exporting `models/best_flipkart_csat_pipeline.joblib`.
- `Flipkart_CSAT_Insights_Presentation.pptx` — 8-slide executive presentation summarizing findings and CX recommendations.
- `requirements.txt` — Python dependencies.

## Out-of-Time Evaluation Results (`26 Aug – 31 Aug 2023`, `n = 17,182`)

| Model | Accuracy (%) | Weighted F1 | Macro F1 | Weighted ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Naive Persistence Baseline (y_t = y_t-1)** | **54.44%** | **0.5444** | **0.1957** | **N/A** |
| **Majority-Class Baseline (Dummy)** | **71.82%** | **0.6004** | **0.1672** | **0.5000** |
| Logistic Regression (C = 0.01) | 72.04% | 0.6340 | 0.2282 | 0.6585 |
| Extra Trees (depth = 18) | 72.80% | 0.6255 | 0.2081 | 0.6620 |
| **Random Forest (depth = 18)** | **73.05%** | **0.6358** | **0.2253** | **0.6683** |
