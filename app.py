import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# --- PAGE CONFIG ---
st.set_page_config(page_title="CA-2 ML Project", layout="wide")
st.title("Metabolic Health & Risk Profiler")
st.markdown("**CS303B CA-2 Project Exhibition** | Team Presentation")

# --- LOAD DATA ---
@st.cache_data
def load_data():
    return pd.read_csv('diabetes.csv')

try:
    df = load_data()
except FileNotFoundError:
    st.error("Error: diabetes.csv not found. Please ensure it is in the same folder as app.py")
    st.stop()

# --- SIDEBAR NAVIGATION ---
st.sidebar.header("Pipeline Navigation")
menu = st.sidebar.radio(
    "Go to:", 
    ["1. Input Data & EDA", 
     "2. Data Engineering", 
     "3. Model Training & Metrics"]
)

# --- GLOBAL DATA CLEANING (Happens silently so all tabs have access) ---
# 1. Handle Zeros
cols_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df_clean = df.copy()
df_clean[cols_with_zeros] = df_clean[cols_with_zeros].replace(0, np.nan)
df_clean.fillna(df_clean.median(), inplace=True)

# 2. IQR Outlier Removal
Q1 = df_clean.quantile(0.25)
Q3 = df_clean.quantile(0.75)
IQR = Q3 - Q1
df_final = df_clean[~((df_clean < (Q1 - 1.5 * IQR)) | (df_clean > (Q3 + 1.5 * IQR))).any(axis=1)]

# ==========================================
# TAB 1: Input Data & EDA
# ==========================================
if menu == "1. Input Data & EDA":
    st.header("Exploratory Data Analysis (EDA)")
    
    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("Raw Input Data")
        st.write(f"**Shape:** {df.shape[0]} rows, {df.shape[1]} columns")
        st.dataframe(df.head(10))
    
    with col2:
        st.subheader("Feature Correlation Heatmap")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
        st.pyplot(fig)
        st.info("💡 **Insight:** Glucose and BMI show the highest correlation with the Diabetes Outcome.")

# ==========================================
# TAB 2: Data Engineering & Cleaning
# ==========================================
elif menu == "2. Data Engineering":
    st.header("Data Cleaning & Feature Engineering")

    st.subheader("1. Handling Biologically Impossible Zeros")
    st.write("Variables like Blood Pressure and BMI cannot be 0. We replaced 0s with the column median.")
    
    # Show comparison
    zero_counts = (df[cols_with_zeros] == 0).sum()
    st.write("**Zeros Found Before Cleaning:**")
    st.bar_chart(zero_counts)

    st.subheader("2. Outlier Removal (IQR Method)")
    st.write(f"Removed extreme outliers beyond 1.5x the Interquartile Range.")
    st.success(f"Final usable dataset shape: {df_final.shape[0]} rows, {df_final.shape[1]} columns")
    st.dataframe(df_final.head())

# ==========================================
# TAB 3: Model Selection, Training & Metrics
# ==========================================
elif menu == "3. Model Training & Metrics":
    st.header("Model Selection & Performance")

    # Data Split
    X = df_final.drop('Outcome', axis=1)
    y = df_final['Outcome']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Model Configuration")
        st.write(f"**Data Split:** 80% Training ({X_train.shape[0]} rows) / 20% Testing ({X_test.shape[0]} rows)")
        model_choice = st.selectbox("Select Algorithm:", ["Logistic Regression", "Random Forest"])
        train_btn = st.button("Train Model & Evaluate", type="primary")

    if train_btn:
        with col2:
            st.subheader("Training Results")
            if model_choice == "Logistic Regression":
                model = LogisticRegression(max_iter=1000)
            else:
                model = RandomForestClassifier(random_state=42)

            # K-Fold Validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=5)
            st.write(f"**5-Fold CV Mean Accuracy:** {cv_scores.mean()*100:.2f}%")
            
            # Train and Predict
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            
           # Final Metrics
            st.markdown("### Final Performance on Test Data")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accuracy", f"{accuracy_score(y_test, y_pred)*100:.1f}%")
            m2.metric("Precision", f"{precision_score(y_test, y_pred)*100:.1f}%")
            m3.metric("Recall", f"{recall_score(y_test, y_pred)*100:.1f}%")
            m4.metric("F1 Score", f"{f1_score(y_test, y_pred)*100:.1f}%")