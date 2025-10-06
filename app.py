from cmath import nan
from datetime import date
import streamlit as st
import numpy as np
import pandas as pd

from helper import (
    data,
    seconddata,
    match_elements,
    describe,
    outliers,
    drop_items,
    download_data,
    filter_data,
    num_filter_data,
    rename_columns,
    clear_image_cache,
    handling_missing_values,
    data_wrangling
)
from backend.data_cleaning import process_data
from backend.eda_report import generate_eda_report

# ================= Streamlit Page Config =================
st.set_page_config(
    page_title="📊 DataViz Automator",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/anmol2905/InsightFlow-Analytics',
        'Report a bug': "https://github.com/anmol2905/InsightFlow-Analytics/issues/new",
        'About': "# 🚀 DataViz Automator \n *Your gateway to powerful data insights!*"
    }
)
# Custom CSS for theme customization
st.markdown("""
<style>
    /* Main app background - Professional beige */
    .stApp {
        background-color: #FAF8F3;
        background-image: 
            linear-gradient(45deg, rgba(139, 69, 19, 0.02) 25%, transparent 25%), 
            linear-gradient(-45deg, rgba(139, 69, 19, 0.02) 25%, transparent 25%), 
            linear-gradient(45deg, transparent 75%, rgba(139, 69, 19, 0.02) 75%), 
            linear-gradient(-45deg, transparent 75%, rgba(139, 69, 19, 0.02) 75%);
        background-size: 60px 60px;
        background-position: 0 0, 0 30px, 30px -30px, -30px 0px;
    }
    
    /* Sidebar - Professional dark theme */
    .stSidebar {
        background: linear-gradient(180deg, #2C3E50 0%, #34495E 100%);
        border-right: 3px solid #BDC3C7;
    }
    
    .stSidebar .stSidebar-content {
        background: transparent;
    }
    
    /* Sidebar text styling - Enhanced visibility */
    .stSidebar h1, .stSidebar h2, .stSidebar h3 {
        color: #FFFFFF !important;
        font-weight: 700;
        text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.5);
    }
    
    .stSidebar .stMarkdown p {
        color: #FFFFFF !important;
        font-weight: 500;
        text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.3);
    }
    
    /* Sidebar labels and text */
    .stSidebar label {
        color: #FFFFFF !important;
        font-weight: 600;
        text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.5);
    }
    
    /* Sidebar file uploader text */
    .stSidebar .stFileUploader label {
        color: #FFFFFF !important;
        font-weight: 600;
    }
    
    /* Sidebar multiselect label */
    .stSidebar .stMultiSelect label {
        color: #FFFFFF !important;
        font-weight: 600;
    }
    
    /* Sidebar selectbox label */  
    .stSidebar .stSelectbox label {
        color: #FFFFFF !important;
        font-weight: 600;
    }
    
    /* Sidebar text input label */
    .stSidebar .stTextInput label {
        color: #FFFFFF !important;
        font-weight: 600;
    }
    
    /* Sidebar help text */
    .stSidebar .help {
        color: #E8E8E8 !important;
    }
    
    /* Sidebar divider */
    .stSidebar hr {
        border-color: #5D6D7E;
        margin: 1rem 0;
    }
    
    /* Professional button styling */
    .stButton > button {
        background: linear-gradient(135deg, #3498DB 0%, #2980B9 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        box-shadow: 0 2px 8px rgba(52, 152, 219, 0.3);
        transition: all 0.3s ease;
        text-transform: uppercase;
        font-size: 0.85rem;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #2980B9 0%, #1F4E79 100%);
        box-shadow: 0 4px 12px rgba(52, 152, 219, 0.4);
        transform: translateY(-1px);
    }
    
    /* Data containers - Clean white with subtle shadow */
    .stDataFrame, .element-container .stDataFrame > div {
        background-color: #FFFFFF;
        border-radius: 12px;
        box-shadow: 0 2px 15px rgba(0, 0, 0, 0.08);
        border: 1px solid #E8E8E8;
        padding: 1rem;
    }
    
    /* Info boxes - Professional styling */
    .stAlert {
        border-radius: 10px;
        border-left: 4px solid #3498DB;
        background-color: rgba(255, 255, 255, 0.95);
        backdrop-filter: blur(5px);
    }
    
    /* Select boxes - Corporate styling */
    .stSelectbox > div > div {
        background-color: #FFFFFF;
        border: 2px solid #D5D8DC;
        border-radius: 8px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
    }
    
    .stSelectbox > div > div:focus-within {
        border-color: #3498DB;
        box-shadow: 0 0 0 3px rgba(52, 152, 219, 0.1);
    }
    
    /* Multiselect - Professional styling */
    .stMultiSelect > div > div {
        background-color: #FFFFFF;
        border: 2px solid #D5D8DC;
        border-radius: 8px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
    }
    
    .stMultiSelect > div > div:focus-within {
        border-color: #3498DB;
        box-shadow: 0 0 0 3px rgba(52, 152, 219, 0.1);
    }
    
    /* Input fields */
    .stTextInput > div > div > input {
        background-color: #FFFFFF;
        border: 2px solid #D5D8DC;
        border-radius: 8px;
        padding: 0.75rem;
        font-size: 1rem;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #3498DB;
        box-shadow: 0 0 0 3px rgba(52, 152, 219, 0.1);
    }
    
    /* Headers - Professional typography */
    h1, h2, h3 {
        color: #2C3E50 !important;
        font-weight: 601;
        letter-spacing: -0.5px;
    }
    
    h1 {
        border-bottom: 3px solid #3498DB;
        padding-bottom: 0.5rem;
    }
    
    /* Metrics and KPI styling */
    .metric-container {
        background: linear-gradient(135deg, #FFFFFF 0%, #F8F9FA 100%);
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
        border-left: 4px solid #3498DB;
    }
    
    /* File uploader */
    .stFileUploader > div {
        background-color: #FFFFFF;
        border: 2px dashed #BDC3C7;
        border-radius: 12px;
        padding: 2rem;
        text-align: center;
    }
    
    .stFileUploader > div:hover {
        border-color: #3498DB;
        background-color: #F8F9FA;
    }
    
    /* Radio buttons - Corporate style */
    .stRadio > div {
        background-color: rgba(255, 255, 255, 0.8);
        border-radius: 8px;
        padding: 1rem;
        border: 1px solid #E8E8E8;
    }
    
    /* Expander - Professional */
    .streamlit-expanderHeader {
        background-color: #34495E;
        color: white;
        border-radius: 8px;
        font-weight: 600;
    }
    
    .streamlit-expanderContent {
        background-color: #FFFFFF;
        border: 1px solid #E8E8E8;
        border-radius: 0 0 8px 8px;
    }
    
    /* Charts background */
    .js-plotly-plot {
        background-color: #FFFFFF !important;
        border-radius: 12px;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
    }
    
    /* Footer styling */
    .stMarkdown p {
        color: #5D6D7E;
    }
    
    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: #F1F2F6;
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: #BDC3C7;
        border-radius: 4px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: #95A5A6;
    }
</style>

""", unsafe_allow_html=True)

# ================= Sidebar =================
st.sidebar.title("🔍 DataViz Automator")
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
excel_type = [
    "vnd.ms-excel",
    "vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "vnd.oasis.opendocument.spreadsheet",
    "vnd.oasis.opendocument.text"
]

uploaded_file = st.sidebar.file_uploader(
    "📂 Upload Your Dataset",
    type=file_format_type,
    help="Supported formats: CSV, TXT, XLS, XLSX, ODS, ODT"
)

# ================= Main Logic =================
if uploaded_file is not None:

    file_type = uploaded_file.type.split("/")[1]

    # Load dataset
    if file_type == "plain":
        separator = st.sidebar.text_input(
            "🔗 Enter data separator:",
            max_chars=5,
            placeholder="e.g., , or ; or |"
        )
        data = data(uploaded_file, file_type, separator)
    elif file_type in excel_type:
        data = data(uploaded_file, file_type)
    else:
        data = data(uploaded_file, file_type)

    # Preprocessing
    if st.sidebar.checkbox("🛠️ Apply Preprocessing"):
        st.info("⚡ Running preprocessing functions...")
        data = process_data(data)
        st.success("✅ Preprocessing completed!")

    # EDA Report
    if st.sidebar.button("📄 Generate Report"):
        report_file = generate_eda_report(data)
        with open(report_file, "rb") as f:
            st.download_button("📥 Download Report", data=f, file_name="eda_report.html")
        st.success("📄 Report generated!")

    # Dataset description
    describe_df, shape, columns, num_category, str_category, null_values, dtypes, unique, str_category, column_with_null_values = describe(data)

    # Multi-function selection
    multi_function_selector = st.sidebar.multiselect(
        "🎯 Select Analysis Tools:",
        functions,
        default=["📋 Overview"],
        help="Choose one or more analysis tools to explore your data"
    )

    # ================= Dataset Preview =================
    st.markdown("## 📊 Dataset Preview")
    st.dataframe(data, use_container_width=True)
    st.markdown("---")

    # ================= Overview =================
    if "📋 Overview" in multi_function_selector:
        st.markdown("## 📈 Dataset Analysis Overview")
        with st.expander("📋 Statistical Description", expanded=True):
            st.write(describe_df)

        st.markdown("### 📊 Key Dataset Metrics")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown("#### 💾 Basic Information")
            st.info(f"**📄 Dataset Name:** {uploaded_file.name}")
            file_size = round((uploaded_file.size * 0.000977) * 0.000977, 2)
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

    # ================= Outliers =================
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

    # ================= Drop Columns =================
    if "🗑️ Drop Columns" in multi_function_selector:
        st.markdown("## 🗑️ Column Removal Tool")
        multiselected_drop = st.multiselect(
            "🎯 Select columns to remove:",
            data.columns,
            help="Choose one or multiple columns you want to drop from the dataset"
        )
        if multiselected_drop:
            dropped = drop_items(data, multiselected_drop)
            st.markdown("### ✅ Updated Dataset")
            st.success(f"Successfully removed {len(multiselected_drop)} column(s)")
            st.dataframe(dropped, use_container_width=True)
            download_data(dropped, label="✨ Download Cleaned Dataset")
        else:
            st.info("👆 Select columns you want to remove from your dataset")

    # ================= Drop Categorical Rows =================
    if "🔻 Drop Categorical Rows" in multi_function_selector:
        st.markdown("## 🔻 Categorical Data Filtering")
        filter_column_selection = st.selectbox(
            "📋 Select column to filter:",
            options=data.columns,
            help="Choose the column containing categorical values you want to filter"
        )
        filtered_value_selection = st.multiselect(
            f"🎯 Select values to REMOVE from '{filter_column_selection}' column:",
            data[filter_column_selection].unique(),
            help="Select one or more values that you want to exclude from your dataset"
        )
        if filtered_value_selection:
            filtered_data = filter_data(data, filter_column_selection, filtered_value_selection)
            st.markdown("### ✅ Filtered Dataset")
            st.success(f"Removed rows containing: {', '.join(map(str, filtered_value_selection))}")
            st.dataframe(filtered_data, use_container_width=True)
            download_data(filtered_data, label="🔽 Download Filtered Data")
        else:
            st.info("👆 Select values you want to remove from the dataset")

    # ================= Drop Numeric Rows =================
    if "🔢 Drop Numeric Rows" in multi_function_selector:
        st.markdown("## 🔢 Numeric Data Range Filtering")
        option = st.radio(
            "🎯 Choose filtering method:",
            ('🗑️ Delete data inside the range', '✂️ Delete data outside the range'),
            help="Choose whether to remove data within or outside the selected range"
        )
        num_filter_column_selection = st.selectbox(
            "📊 Select numeric column:",
            options=num_category,
            help="Choose the numeric column you want to filter"
        )
        if num_filter_column_selection:
            selection_range = sorted([x for x in data[num_filter_column_selection].unique() if not np.isnan(x)])
            start_value, end_value = st.select_slider(
                '🎚️ Select value range:',
                options=selection_range,
                value=(min(selection_range), max(selection_range)),
                help="Drag the slider to select the range of values"
            )
            if option == "🗑️ Delete data inside the range":
                st.warning(f'⚠️ Removing all values between **{int(start_value)}** and **{int(end_value)}**')
                num_filtered_data = num_filter_data(data, start_value, end_value, num_filter_column_selection, param="Delete data inside the range")
            else:
                st.info(f'✂️ Keeping only values between **{int(start_value)}** and **{int(end_value)}**')
                num_filtered_data = num_filter_data(data, start_value, end_value, num_filter_column_selection, param="Delete data outside the range")
            st.markdown("### ✅ Filtered Dataset")
            st.dataframe(num_filtered_data, use_container_width=True)
            download_data(num_filtered_data, label="🔢 Download Numeric Filtered Data")

    # ================= Rename Columns =================
    if "✏️ Rename Columns" in multi_function_selector:
        st.markdown("## ✏️ Column Renaming Tool")
        if 'rename_dict' not in st.session_state:
            st.session_state.rename_dict = {}

        rename_column_selector = st.selectbox("📝 Select column to rename:", options=data.columns)
        rename_text_data = st.text_input(f"✨ Enter new name for '{rename_column_selector}':", max_chars=50)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("📝 Draft Changes"):
                if rename_text_data:
                    st.session_state.rename_dict[rename_column_selector] = rename_text_data
                    st.success(f"✅ Drafted: '{rename_column_selector}' → '{rename_text_data}'")
                else:
                    st.error("❌ Please enter a new column name")
        with col2:
            if st.button("🚀 Apply Changes"):
                if st.session_state.rename_dict:
                    renamed_data = rename_columns(data, st.session_state.rename_dict)
                    st.markdown("### ✅ Updated Dataset with New Column Names")
                    st.dataframe(renamed_data, use_container_width=True)
                    download_data(renamed_data, label="✏️ Download Renamed Dataset")
                    st.session_state.rename_dict = {}
                    st.success("🎉 Column renaming completed successfully!")
                else:
                    st.error("❌ No changes drafted. Please draft changes first.")
        if st.session_state.rename_dict:
            st.markdown("### 📋 Drafted Changes:")
            st.code(st.session_state.rename_dict)

    # ================= Display Plot =================
    if "📊 Display Plot" in multi_function_selector:
        st.markdown("## 📊 Data Visualization")
        multi_bar_plotting = st.multiselect("🎯 Select categorical columns to visualize:", str_category)
        if multi_bar_plotting:
            for column in multi_bar_plotting:
                st.markdown(f"### 📊 Distribution of **{column}**")
                try:
                    value_counts = data[column].value_counts().reset_index()
                    value_counts.columns = [column, 'Count']
                    value_counts = value_counts.sort_values('Count', ascending=False).head(20)
                    st.bar_chart(value_counts.set_index(column), y='Count', use_container_width=True, height=400)
                except Exception as e:
                    st.error(f"❌ Error creating chart for column '{column}': {str(e)}")
                    st.dataframe(data[column].value_counts().head(10))
        else:
            st.info("👆 Select categorical columns to generate visualizations")

    # ================= Handling Missing Data =================
    if "🛠️ Handling Missing Data" in multi_function_selector:
        st.markdown("## 🛠️ Missing Data Management")
        handling_missing_value_option = st.radio(
            "🎯 Choose your approach:",
            ("🗑️ Drop Null Values", "🔧 Fill Missing Values")
        )
        if handling_missing_value_option == "🗑️ Drop Null Values":
            droped_null_value = handling_missing_values(data, "Drop Null")
            st.dataframe(droped_null_value)
        else:
            st.info("🔧 Fill Missing Values feature active")

    # ================= Data Wrangling =================
    if "🔧 Data Wrangling" in multi_function_selector:
        st.markdown("## 🔧 Advanced Data Wrangling")
        st.info("🔧 Data wrangling feature active")

    st.sidebar.markdown("---")
    if st.sidebar.button("🗑️ Clear Cache & Clean Up"):
        clear_image_cache()
        st.sidebar.success("✅ Cache cleared successfully!")

# ================= Welcome Screen =================
else:
    st.markdown("# 🔍 DataViz Automator !")
    st.markdown("### 🚀 Your Gateway to Powerful Data Analysis")

