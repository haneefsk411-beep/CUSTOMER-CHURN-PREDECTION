📊 Customer Churn Prediction Using Machine Learning
📌 Project Overview

Customer churn prediction is a critical task for businesses aiming to retain customers and reduce revenue loss.
This project uses machine learning classification algorithms to predict whether a customer is likely to churn (leave the  service) based on historical business and behavioral data.

Multiple models are trained, compared, and evaluated to identify the best-performing approach.

🎯 Objectives

Analyze customer behavior using exploratory data analysis (EDA)

Preprocess and prepare data for machine learning

Train and compare multiple classification models

Identify the most accurate model for churn prediction

Evaluate model performance using standard metrics

🧠 Machine Learning Models Used

Logistic Regression

Decision Tree Classifier

Random Forest Classifier

Support Vector Machine (SVM)

Neural Network (MLP Classifier)

🗂️ Dataset Description

The dataset contains customer-related attributes such as:

Feature	Description
tenure_months	Duration of customer association
monthly_logins	Number of monthly logins
monthly_fee	Monthly subscription cost
total_revenue	Total revenue generated
support_tickets	Number of support requests
csat_score	Customer satisfaction score
contract_type	Type of customer contract
customer_segment	Customer category
churn	Target variable (0 = No, 1 = Yes)
🔧 Technologies & Libraries Used

Python

Pandas

NumPy

Matplotlib

Seaborn

Scikit-learn

🔍 Project Workflow

Data Loading & Inspection

Load CSV dataset

Understand structure and summary statistics

Data Preprocessing

Handle missing values

Encode categorical variables

Feature scaling using StandardScaler

Exploratory Data Analysis (EDA)

Scatter plots

Histograms

Correlation heatmap

Model Training

Train multiple ML models

Apply scaling only where required

Model Evaluation

Accuracy score comparison

Confusion matrix

Classification report

📈 Results

All models were evaluated on the test dataset

Random Forest Classifier showed the best overall performance

Confusion matrix and classification report were used for detailed evaluation

🧪 Evaluation Metrics

Accuracy

Precision

Recall

F1-score

Confusion Matrix

✅ Key Insights

Tree-based models perform well on mixed-type business data

Feature scaling significantly improves performance of SVM and Neural Networks

Random Forest reduces overfitting and improves prediction stability

🚀 How to Run the Project

Install required libraries:

pip install pandas matplotlib seaborn scikit-learn


Update dataset path in the code:

pd.read_csv("path_to_dataset.csv")


Run the Python script:

python churn_prediction.py

📌 Conclusion

This project demonstrates how machine learning can be effectively used to predict customer churn.
By identifying customers at risk of leaving, businesses can take proactive measures to improve customer retention and long-term profitability.

👨‍💻 Author

Haneef Shaik
Machine Learning & Data Analytics Enthusiast
