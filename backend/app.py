from flask import Flask, request, jsonify
import pandas as pd
import json
from flask_cors import CORS
from data_cleaning import process_data
from eda_report import generate_eda_report


app = Flask(__name__)
CORS(app)
@app.route('/ping', methods=['GET'])
def ping():
    return jsonify({"status": "ok"})

@app.route('/clean-data', methods=['POST'])
def clean_data():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']
    df = pd.read_csv(file)
    
    # Extract options
    options = request.form.to_dict()

    # Parse flags
    use_smart_impute = options.get("use_smart_impute", "false").lower() == "true"
    fix_dates = options.get("fix_dates", "false").lower() == "true"
    fix_currency = options.get("fix_currency", "false").lower() == "true"
    outlier_method = options.get("outlier_method", "None")

    # Safe parsing of advanced config
    try:
        rename_dict = json.loads(options.get("rename_dict", "{}"))
        category_filter = json.loads(options.get("category_filter", "{}"))
        numeric_filter = json.loads(options.get("numeric_filter", "{}"))
        groupby_info = json.loads(options.get("groupby_info", "{}"))
    except json.JSONDecodeError:
        return jsonify({"error": "Invalid JSON format in options"}), 400

    columns_to_drop = [col.strip() for col in options.get("columns_to_drop", "").split(",")] if options.get("columns_to_drop") else None

    # Optional debug logging
    print("📥 Received options:")
    print(f"→ Outlier: {outlier_method}")
    print(f"→ Imputation: {use_smart_impute}")
    print(f"→ Fix Dates: {fix_dates}")
    print(f"→ Fix Currency: {fix_currency}")
    print(f"→ Rename: {rename_dict}")
    print(f"→ Drop Columns: {columns_to_drop}")

    # Process
    cleaned_df = process_data(
        df,
        outlier_method=outlier_method,
        use_smart_impute=use_smart_impute,
        fix_dates=fix_dates,
        fix_currency=fix_currency,
        columns_to_drop=columns_to_drop,
        rename_dict=rename_dict,
        category_filter=category_filter,
        numeric_filter=numeric_filter,
        groupby_info=groupby_info
    )
@app.route('/eda-report', methods=['POST'])
def eda_report():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']
    df = pd.read_csv(file)

    report = generate_eda_report(df)

    return jsonify({"eda_report": report})


if __name__ == '__main__':
    app.run(debug=True)
