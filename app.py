
import streamlit as st
import pandas as pd

from svm_classification import run_svm_classification
from svm_regression import run_svm_regression

st.set_page_config(
    page_title="SVM Classification & Regression Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📱 iPhone Sales - SVM Dashboard")

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("iphone_sales_dataset.csv")

st.subheader("📌 Original Dataset")
st.dataframe(df, use_container_width=True)

# ==========================================
# CLEAN DATASET
# ==========================================

clean_df = df.copy()

numeric_columns = clean_df.select_dtypes(include='number').columns

for col in numeric_columns:
    clean_df[col] = clean_df[col].fillna(clean_df[col].mean())

clean_df = clean_df.drop_duplicates()

st.subheader("🧹 Cleaned Dataset")
st.dataframe(clean_df, use_container_width=True)

numeric_df = clean_df.select_dtypes(include='number')

# ==========================================
# RUN MODELS
# ==========================================

run_svm_classification(numeric_df)

run_svm_regression(numeric_df)
