# Customer Churn Visualization Dashboard

An interactive data analytics and machine learning dashboard built using **Python and Streamlit** to analyze customer churn behavior in a banking dataset.

##  Project Overview
This dashboard helps identify:
- Customer churn patterns
- Regional churn differences
- Credit score impact on churn
- Loan decision insights
- Churn prediction using Machine Learning

## Features
- Interactive geography filtering
- KPI metrics (Churn Rate, Avg Credit Score, Model Accuracy)
- Churn analysis by gender and geography
- Correlation heatmap
- Credit score categorization and loan decision logic
- Logistic Regression model for churn prediction

##  Machine Learning
- Model: Logistic Regression
- Features used:
  - CreditScore
  - Age
  - Balance
  - EstimatedSalary
- Achieved ~79% prediction accuracy

##  Tech Stack
- Python
- Pandas
- Seaborn
- Matplotlib
- Scikit-learn
- Streamlit

##  How to Run
```bash
pip install -r requirements.txt
streamlit run dashboard.py

