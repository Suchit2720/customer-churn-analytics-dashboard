import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ----------------------------------------
# LOAD DATA
# ----------------------------------------

df = pd.read_csv("Churn_Modelling.csv")

# ----------------------------------------
# 1️ CREDIT SCORE CATEGORY
# ----------------------------------------

def credit_score_category(score):
    if score < 580:
        return "Poor"
    elif score < 670:
        return "Fair"
    elif score < 740:
        return "Good"
    elif score < 800:
        return "Very Good"
    else:
        return "Excellent"

df["CreditScore Remarks"] = df["CreditScore"].apply(credit_score_category)

# ----------------------------------------
# 2️ LOAN DECISION LOGIC
# ----------------------------------------

def loanDecision(category):
    if category in ["Poor", "Fair"]:
        return "Rejected"
    elif category == "Good":
        return "Further Info Required"
    elif category == "Excellent":
        return "Loan Granted up to 100,000"
    else:
        return "Unknown"

df["LoanDecision"] = df["CreditScore Remarks"].apply(loanDecision)

# ----------------------------------------
# 3️ MACHINE LEARNING MODEL (LOGISTIC REGRESSION)
# ----------------------------------------

X = df[["CreditScore", "Age", "Balance", "EstimatedSalary"]]
y = df["Exited"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))

# ----------------------------------------
# 4️ STREAMLIT DASHBOARD UI
# ----------------------------------------

st.title("Customer Churn Visualization Dashboard")

# ----------------------------------------
# FILTERS
# ----------------------------------------

st.subheader("Filter Data")

geo_filter = st.multiselect(
    "Select Geography",
    options=df["Geography"].unique(),
    default=df["Geography"].unique()
)

filtered_df = df[df["Geography"].isin(geo_filter)]

# ----------------------------------------
# KPI METRICS
# ----------------------------------------

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", len(filtered_df))
col2.metric("Churn Rate", f"{filtered_df['Exited'].mean() * 100:.2f}%")
col3.metric("Avg Credit Score", int(filtered_df["CreditScore"].mean()))
col4.metric("ML Model Accuracy", f"{accuracy * 100:.2f}%")

# ----------------------------------------
# VISUALIZATIONS
# ----------------------------------------

# Churn Count
st.header("Churn vs Non-Churn Count")
fig, ax = plt.subplots()
sns.countplot(x="Exited", data=filtered_df)
st.pyplot(fig)

# Geography
st.header("Churn by Geography")
fig, ax = plt.subplots()
sns.countplot(x="Geography", hue="Exited", data=filtered_df)
st.pyplot(fig)

# Gender
st.header("Churn by Gender")
fig, ax = plt.subplots()
sns.countplot(x="Gender", hue="Exited", data=filtered_df)
st.pyplot(fig)

# Heatmap
st.header("Heatmap of Correlations")
fig, ax = plt.subplots(figsize=(10, 7))
sns.heatmap(filtered_df.corr(numeric_only=True), annot=True, cmap="coolwarm")
st.pyplot(fig)

# Loan Decision
st.header("Loan Decision by Credit Score Category")

order = ["Poor", "Fair", "Good", "Very Good", "Excellent"]

fig, ax = plt.subplots(figsize=(12, 6))
sns.countplot(
    x="CreditScore Remarks",
    hue="LoanDecision",
    data=filtered_df,
    order=order
)
plt.xticks(rotation=15)
plt.xlabel("Credit Score Category")
plt.ylabel("Count")
plt.title("Loan Decision by Credit Score Category")
plt.legend(title="Loan Decision")
st.pyplot(fig)