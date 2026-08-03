import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import openpyxl
from openai import OpenAI

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve
)

# ---------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="Early-Tenure Attrition Warning System",
    page_icon="👔",
    layout="wide"
)

sns.set_theme(style="whitegrid")

# ---------------------------------------------------------
# Data Loading & Label Mapping Functions
# ---------------------------------------------------------
@st.cache_data
def load_data_and_mappings(file_path="HR_Attrition_ModelReady_10000 (1).xlsx"):
    xls = pd.ExcelFile(file_path)
    df = pd.read_excel(xls, sheet_name="Model_Ready_Data")
    
    # Load category legend mappings if available
    mappings = {}
    if "Legend" in xls.sheet_names:
        legend_df = pd.read_excel(xls, sheet_name="Legend")
        for col in legend_df["Column"].unique():
            sub = legend_df[legend_df["Column"] == col]
            mappings[col] = dict(zip(sub["Encoded_Value"], sub["Original_Category"]))
            
    return df, mappings

@st.cache_resource
def train_baseline_model(df):
    X = df.drop(columns=["Employee Code", "IsResigned"])
    y = df["IsResigned"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model, X_train, X_test, y_train, y_test

# Load data and model
try:
    df, legend_mappings = load_data_and_mappings()
    model, X_train, X_test, y_train, y_test = train_baseline_model(df)
except Exception as e:
    st.error(f"Error loading data file 'HR_Attrition_ModelReady_10000 (1).xlsx': {e}")
    st.stop()

# ---------------------------------------------------------
# Navigation Sidebar
# ---------------------------------------------------------
st.sidebar.title("👔 Navigation")
page = st.sidebar.radio(
    "Select Page:",
    ["1. Dashboard (EDA)", "2. Employee Prediction", "3. Model Insights", "4. AI HR Assistant"]
)

# ---------------------------------------------------------
# PAGE 1: DASHBOARD (EDA)
# ---------------------------------------------------------
if page == "1. Dashboard (EDA)":
    st.title("📊 Early-Tenure Attrition Dashboard (Phase 1)")
    st.markdown("Exploratory Data Analysis and key workforce attrition metrics.")

    # KPI Metrics
    total_emp = len(df)
    resigned_emp = df["IsResigned"].sum()
    stayed_emp = total_emp - resigned_emp
    attrition_rate = (resigned_emp / total_emp) * 100

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Sample Size", f"{total_emp:,}")
    col2.metric("Retained Employees", f"{stayed_emp:,}")
    col3.metric("Resigned Employees", f"{resigned_emp:,}")
    col4.metric("Attrition Rate", f"{attrition_rate:.2f}%")

    st.markdown("---")

    # Dataset Overview Section
    st.subheader("1. Dataset Overview")
    st.write(f"**Dataset Shape:** {df.shape[0]} rows × {df.shape[1]} columns")
    st.write(f"**Missing Values Total:** {df.isnull().sum().sum()}")
    st.write(f"**Duplicate Records:** {df.duplicated().sum()}")

    with st.expander("View Data Types & Descriptive Statistics"):
        st.write("### Summary Statistics")
        st.dataframe(df.describe().T)

    st.markdown("---")

    # Target Analysis
    st.subheader("2. Target Analysis (IsResigned)")
    fig, ax = plt.subplots(figsize=(8, 2.5))
    sns.countplot(y="IsResigned", data=df, palette="viridis", ax=ax)
    ax.set_yticklabels(["Stayed (0)", "Resigned (1)"])
    ax.set_xlabel("Count of Employees")
    st.pyplot(fig)

    st.markdown("---")

    # Feature Analysis
    st.subheader("3. Numerical & Categorical Distributions")
    cat_feature = st.selectbox(
        "Select Categorical Feature to View Attrition Breakdown:",
        ["Business Group", "Department", "Band", "Gender Updated", "Updated Marital Status", "Qualification Category", "Tier", "Zone", "Role/Designation"]
    )

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.countplot(data=df, x=cat_feature, hue="IsResigned", palette="Blues_r", ax=ax)
    plt.xticks(rotation=45)
    st.pyplot(fig)

# ---------------------------------------------------------
# PAGE 2: EMPLOYEE PREDICTION
# ---------------------------------------------------------
elif page == "2. Employee Prediction":
    st.title("🎯 Employee Resignation Risk Predictor (Phase 2 & 6)")
    st.markdown("Input employee parameters below to calculate early-tenure resignation risk.")

    with st.form("prediction_form"):
        st.subheader("Employee Attributes")
        c1, c2, c3 = st.columns(3)

        with c1:
            age = st.slider("Normalized Age (0–1)", 0.0, 1.0, 0.25)
            tenure = st.slider("Normalized Tenure in Months (0–1)", 0.0, 1.0, 0.33)
            lwp = st.slider("Normalized Leave Without Pay (LWP)", 0.0, 1.0, 0.0)
            lwp_status = st.selectbox("LWP Status (0 or 1)", [0, 1])

        with c2:
            avg_inc = st.slider("Normalized Avg Incentive (Last 6 Months)", 0.0, 1.0, 0.10)
            inc1 = st.slider("Incentive1 Percentile", 0.0, 1.0, 0.20)
            inc2 = st.slider("Incentive2 Percentile", 0.0, 1.0, 0.20)
            leaves_priv = st.slider("Privileged Leaves", 0.0, 1.0, 0.0)

        with c3:
            bg = st.selectbox("Business Group Code", sorted(df["Business Group"].unique()))
            dept = st.selectbox("Department Code", sorted(df["Department"].unique()))
            band = st.selectbox("Band Code", sorted(df["Band"].unique()))
            zone = st.selectbox("Zone Code", sorted(df["Zone"].unique()))

        submit = st.form_submit_button("Predict Resignation Risk")

    if submit:
        # Construct input sample aligned with feature columns
        sample_dict = {col: 0 for col in X_train.columns}
        sample_dict.update({
            "Age": age,
            "Tenure in months": tenure,
            "LWP": lwp,
            "Lwp Status": lwp_status,
            "Avg Incentive Last 6 Months": avg_inc,
            "Incentive1 Percentile": inc1,
            "Incentive2 Percentile": inc2,
            "Leaves_Priviledged": leaves_priv,
            "Business Group": bg,
            "Department": dept,
            "Band": band,
            "Zone": zone
        })

        input_df = pd.DataFrame([sample_dict])
        prob = model.predict_proba(input_df)[0][1]
        risk_label = "HIGH RISK" if prob > 0.5 else "LOW RISK"

        st.markdown("---")
        st.subheader("Prediction Result")
        col_res1, col_res2 = st.columns(2)
        col_res1.metric("Risk Status", risk_label)
        col_res2.metric("Resignation Probability", f"{prob * 100:.1f}%")

        # Top drivers using tree feature importances
        st.subheader("Key Drivers / Influential Features")
        importances = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
        st.write(importances.head(5).to_frame("Importance Weight"))

# ---------------------------------------------------------
# PAGE 3: MODEL INSIGHTS
# ---------------------------------------------------------
elif page == "3. Model Insights":
    st.title("📈 Model Performance & Feature Importance (Phase 3, 4 & 5)")
    
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # Model Evaluation Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{acc:.3f}")
    m2.metric("Precision", f"{prec:.3f}")
    m3.metric("Recall", f"{rec:.3f}")
    m4.metric("F1-Score", f"{f1:.3f}")
    m5.metric("ROC-AUC", f"{auc:.3f}")

    st.markdown("---")

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Stayed", "Resigned"], yticklabels=["Stayed", "Resigned"])
        plt.ylabel("Actual")
        plt.xlabel("Predicted")
        st.pyplot(fig)

    with c2:
        st.subheader("ROC Curve")
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        fig, ax = plt.subplots()
        ax.plot(fpr, tpr, label=f"Random Forest (AUC = {auc:.3f})", color="darkorange", lw=2)
        ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right")
        st.pyplot(fig)

    st.markdown("---")
    st.subheader("Global Feature Importance Top 10")
    feat_importances = pd.Series(model.feature_importances_, index=X_train.columns).nlargest(10)
    fig, ax = plt.subplots(figsize=(8, 4))
    feat_importances.plot(kind="barh", ax=ax, color="teal").invert_yaxis()
    st.pyplot(fig)

# ---------------------------------------------------------
# PAGE 4: AI HR ASSISTANT
# ---------------------------------------------------------
elif page == "4. AI HR Assistant":
    st.title("🤖 AI HR Assistant (Phase 7)")
    st.markdown("Ask natural language questions regarding employee attrition risk, feature drivers, and retention strategies.")

    api_key = st.text_input("Enter OpenAI API Key:", type="password")

    user_query = st.text_area(
        "Ask a Question:",
        placeholder="e.g., Which features drive early-tenure resignation the most, and what retention actions should HR take?"
    )

    if st.button("Get AI Analysis"):
        if not api_key:
            st.warning("Please provide a valid OpenAI API Key to use the AI HR Assistant.")
        elif not user_query:
            st.warning("Please enter a question.")
        else:
            try:
                client = OpenAI(api_key=api_key)
                system_prompt = (
                    "You are an expert HR Analytics Assistant. You have access to a Random Forest attrition model trained "
                    "on 10,000 employee records with an accuracy of 93.5% and ROC-AUC of 0.976. The overall early attrition "
                    "rate is 38.5%. The top predictive drivers are Leave Without Pay (LWP), Tenure, Business Group, and "
                    "Incentive Attainment. Provide grounded, actionable, professional advice."
                )
                
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_query}
                    ],
                    temperature=0.3
                )
                
                st.markdown("### HR Assistant Response")
                st.write(response.choices[0].message.content)
            except Exception as err:
                st.error(f"Error communicating with OpenAI API: {err}")
