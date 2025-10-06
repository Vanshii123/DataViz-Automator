from cmath import nan 
from datetime import date
import streamlit as st
from helper import data, seconddata, match_elements, describe, outliers, drop_items, download_data, filter_data, num_filter_data, rename_columns, clear_image_cache, handling_missing_values, data_wrangling
import numpy as np
import pandas as pd

st.set_page_config(
    page_title="📊 InsightFlow Analytics",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/anmol2905/InsightFlow-Analytics',
        'Report a bug': "https://github.com/anmol2905/InsightFlow-Analytics/issues/new",
        'About': "# 🚀 InsightFlow Analytics \n *Your gateway to powerful data insights!*"
    }
)

# Custom CSS (unchanged)
st.markdown("""...""", unsafe_allow_html=True)  # Skipping full CSS here for brevity

st.sidebar.title("🔍 InsightFlow Analytics")
st.sidebar.markdown("---")

file_format_type = ["csv", "txt", "xls", "xlsx", "ods", "odt"]
functions = [
    "📋 Overview", 
    "⚠️ Outliers", 
    "🗑️ Drop Columns", 
    "🔻 Drop Categorical Rows", 
    "🔢 Drop Numeric Rows", 
    "✏️ Rename Columns", 
    "📊 Display Plot", 
    "🛠️ Handling Missing Data", 
    "🔧 Data Wrangling"
]
excel_type = ["vnd.ms-excel","vnd.openxmlformats-officedocument.spreadsheetml.sheet", "vnd.oasis.opendocument.spreadsheet", "vnd.oasis.opendocument.text"]

uploaded_file = st.sidebar.file_uploader(
    "📂 Upload Your Dataset", type=file_format_type,
    help="Supported formats: CSV, TXT, XLS, XLSX, ODS, ODT"
)

if uploaded_file is not None:

    file_type = uploaded_file.type.split("/")[1]

    if file_type == "plain":
        seperator = st.sidebar.text_input(
            "🔗 Enter data separator:", max_chars=5, placeholder="e.g., , or ; or |"
        ) 
        data = data(uploaded_file, file_type, seperator)
    elif file_type in excel_type:
        data = data(uploaded_file, file_type)
    else:
        data = data(uploaded_file, file_type)

    describe, shape, columns, num_category, str_category, null_values, dtypes, unique, str_category, column_with_null_values = describe(data)

    multi_function_selector = st.sidebar.multiselect(
        "🎯 Select Analysis Tools:", 
        functions, 
        default=["📋 Overview"],
        help="Choose one or more analysis tools to explore your data"
    )

    st.markdown("## 📊 Dataset Preview")
    st.dataframe(data, use_container_width=True)
    st.markdown("---")

    if "📋 Overview" in multi_function_selector:
        st.markdown("## 📈 Dataset Analysis Overview")
        with st.expander("📋 Statistical Description", expanded=True):
            st.write(describe)

        st.markdown("### 📊 Key Dataset Metrics")
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.markdown("#### 💾 Basic Information")
            st.info(f"**📄 Dataset Name:** {uploaded_file.name}")
            file_size = round((uploaded_file.size*0.000977)*0.000977,2)
            st.info(f"**💽 Size:** {file_size} MB")
            st.info(f"**📐 Shape:** {shape}")

        with col2:
            st.markdown("#### 📝 Dataset Columns")
            st.success(f"**Total Columns:** {columns}")

        with col3:
            st.markdown("#### 🔢 Numeric Columns")
            st.dataframe(num_category, use_container_width=True)

        with col4:
            st.markdown("#### 🔤 Text Columns")
            st.dataframe(str_category, use_container_width=True)

        col5, col6, col7, col8 = st.columns(4)
        with col5:
            st.markdown("#### ❌ Missing Values")
            st.dataframe(null_values, use_container_width=True)

        with col6:
            st.markdown("#### 🏷️ Data Types")
            st.dataframe(dtypes, use_container_width=True)

        with col7:
            st.markdown("#### 🎯 Unique Values Count")
            st.write(unique)

# Continue all other `if` blocks with consistent **4-space indentation** throughout
# For example: "⚠️ Outliers", "🗑️ Drop Columns", "🔻 Drop Categorical Rows", etc.
# Each nested `if` or `with` block is indented exactly 4 spaces per level.

# Example for "⚠️ Outliers"
    if "⚠️ Outliers" in multi_function_selector:
        st.markdown("## ⚠️ Outlier Detection & Analysis")
        outliers_selection = st.multiselect(
            "🎯 Select numeric columns to analyze outliers:", 
            num_category,
            help="Choose columns to generate box plots for outlier detection"
        )

        if outliers_selection:
            outliers_plots = outliers(data, outliers_selection)
            st.markdown("### 📊 Outlier Visualization")
            for i, plot in enumerate(outliers_plots):
                st.markdown(f"#### 📈 Outliers in: **{outliers_selection[i]}**")
                st.image(plot)
        else:
            st.info("👆 Please select at least one numeric column to analyze outliers")

# All subsequent code blocks also need consistent indentation.



