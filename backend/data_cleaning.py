import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
import warnings

warnings.filterwarnings("ignore")  # Avoid unnecessary log clutter


def remove_duplicates(df):
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    print(f"✅ Removed {before - after} duplicate rows.")
    return df


def detect_outliers(df, method="Isolation Forest"):
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if numeric_cols.empty:
        print("⚠️ No numeric columns found for outlier detection.")
        return df

    df_numeric = df[numeric_cols].dropna()
    if df_numeric.empty:
        print("⚠️ No complete numeric rows for outlier detection.")
        return df

    try:
        if method == "Isolation Forest":
            model = IsolationForest(contamination=0.05, random_state=42)
            mask = model.fit_predict(df_numeric)
            keep_idx = df_numeric.index[mask == 1]
        elif method == "DBSCAN":
            scaled = StandardScaler().fit_transform(df_numeric)
            model = DBSCAN(eps=1.5, min_samples=5)
            labels = model.fit_predict(scaled)
            keep_idx = df_numeric.index[labels != -1]
        else:
            print("⚠️ Unknown method.")
            return df

        cleaned_df = df.loc[keep_idx]
        print(f"✅ Outliers removed using {method}: {len(df) - len(cleaned_df)} rows dropped.")
        return cleaned_df
    except Exception as e:
        print(f"❌ Outlier detection failed: {e}")
        return df


def smart_imputation(df):
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if numeric_cols.empty:
        print("⚠️ No numeric columns for imputation.")
        return df

    missing_count = df[numeric_cols].isnull().sum().sum()
    if missing_count == 0:
        print("✅ No missing numeric values.")
        return df

    imputer = KNNImputer(n_neighbors=3)
    df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
    print(f"✅ Imputed {missing_count} missing numeric values.")
    return df


def fix_date_format(df):
    for col in df.columns:
        if df[col].dtype in ['object', 'int64', 'float64']:
            try:
                parsed = pd.to_datetime(df[col], unit='ms', errors='coerce')
                if parsed.notna().sum() > 0:
                    df[col] = parsed.dt.strftime('%Y-%m-%d')
                    print(f"📅 Parsed timestamp in column: {col}")
            except Exception:
                continue

    # Replace invalid epoch dates
    df.replace("1970-01-01", pd.NA, inplace=True)
    return df


def fix_currency_format(df):
    cleaned_cols = []
    for col in df.select_dtypes(include=[object]):
        if df[col].str.contains(r'[$€₹,]', regex=True, na=False).any():
            try:
                df[col] = pd.to_numeric(df[col].replace(r'[^0-9.\-]', '', regex=True), errors='coerce')
                cleaned_cols.append(col)
            except Exception as e:
                print(f"⚠️ Could not parse currency in '{col}': {e}")

    if cleaned_cols:
        print(f"✅ Cleaned currency format for: {', '.join(cleaned_cols)}")
    else:
        print("ℹ️ No currency-format columns detected.")
    return df

def generate_eda_report(df):
    report = {}

    # 1. Missing value percentage
    missing = df.isnull().mean() * 100
    missing = missing[missing > 0].sort_values(ascending=False)
    report["missing_values"] = missing.round(2).to_dict()

    # 2. Categorical vs Numerical split
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=["number"]).columns.tolist()
    total_cols = len(df.columns)

    report["column_type_split"] = {
        "numerical": len(num_cols),
        "categorical": len(cat_cols),
        "insight": f"{round(len(cat_cols)/total_cols * 100, 2)}% categorical – suitable for Decision Trees"
    }

    # 3. Correlation (top 3 interesting correlations)
    corr = df.corr(numeric_only=True)
    corr_pairs = corr.unstack().dropna()
    corr_pairs = corr_pairs[corr_pairs < 1.0]
    top_corr = corr_pairs.abs().sort_values(ascending=False).drop_duplicates().head(3)
    report["top_correlations"] = top_corr.round(2).to_dict()

    # 4. Outlier detection (using IQR)
    outliers = {}
    for col in num_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        outlier_count = df[(df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)].shape[0]
        if outlier_count > 0:
            outliers[col] = outlier_count

    report["outliers"] = outliers

    return report

def process_data(df, outlier_method=None, use_smart_impute=False,
                 fix_dates=False, fix_currency=False,
                 columns_to_drop=None, rename_dict=None,
                 category_filter=None, numeric_filter=None,
                 groupby_info=None):
    """Main pipeline function."""

    df = remove_duplicates(df)

    if columns_to_drop:
        df.drop(columns=[col for col in columns_to_drop if col in df.columns], inplace=True)

    if rename_dict:
        df.rename(columns=rename_dict, inplace=True)

    if category_filter:
        col = category_filter.get("column")
        values = category_filter.get("values", [])
        if col in df.columns:
            df = df[~df[col].isin(values)]

    if numeric_filter:
        col = numeric_filter.get("column")
        min_val = numeric_filter.get("min")
        max_val = numeric_filter.get("max")
        if col in df.columns:
            df = df[(df[col] >= min_val) & (df[col] <= max_val)]

    if groupby_info:
        group_col = groupby_info.get("group_col")
        agg_col = groupby_info.get("agg_col")
        agg_func = groupby_info.get("agg_func")
        if group_col and agg_col and agg_func:
            if agg_col != group_col and pd.api.types.is_numeric_dtype(df[agg_col]):
                df = df.groupby(group_col)[agg_col].agg(agg_func).reset_index()

    if outlier_method and outlier_method != "None":
        df = detect_outliers(df, method=outlier_method)

    if use_smart_impute:
        df = smart_imputation(df)

    if fix_dates:
        df = fix_date_format(df)

    if fix_currency:
        df = fix_currency_format(df)

    # 👇👇 Add EDA report generation here
    eda_report = generate_eda_report(df)

    # ✅ Final Preview
    print("✅ Cleaned Data Preview:")
    print(df.head())

    # 👇 Return both cleaned data and eda report
    return df, eda_report

