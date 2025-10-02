# eda_report.py
import pandas as pd
import numpy as np
import json

def generate_eda_report(df):
    report = {}

    # 1. Missing Values Summary
    missing = df.isnull().mean().sort_values(ascending=False)
    missing = missing[missing > 0]
    report['missing_columns'] = [
        {"column": col, "missing_percent": round(pct * 100, 2)} for col, pct in missing.items()
    ]

    # 2. Outlier Detection using IQR
    outliers = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        outlier_mask = (df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)
        outlier_count = outlier_mask.sum()
        if outlier_count > 0:
            outliers[col] = int(outlier_count)
    report['outliers'] = outliers

    # 3. Categorical vs Numerical Columns
    total_cols = df.shape[1]
    categorical_cols = df.select_dtypes(include=['object', 'category']).shape[1]
    numerical_cols = df.select_dtypes(include=[np.number]).shape[1]
    report['column_distribution'] = {
        "total_columns": total_cols,
        "categorical_columns": categorical_cols,
        "numerical_columns": numerical_cols,
        "categorical_percent": round((categorical_cols / total_cols) * 100, 2),
        "numerical_percent": round((numerical_cols / total_cols) * 100, 2)
    }

    # 4. Correlation Insights
    corr = df.select_dtypes(include=[np.number]).corr()
    strong_corr = []
    for i in corr.columns:
        for j in corr.columns:
            if i != j and abs(corr[i][j]) > 0.7:
                strong_corr.append({"col1": i, "col2": j, "correlation": round(corr[i][j], 2)})
    report['strong_correlations'] = strong_corr

    # 5. Data Summary
    report['summary'] = df.describe(include='all').to_dict()

    return report
