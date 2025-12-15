import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv(
    r"C:\Users\HANEEF SHAIK\Downloads\customer_churn_business_dataset.csv"
)

print(df.head())
print(df.info())
print(df.describe())

df.dropna(inplace=True)

features = [
    'tenure_months',
    'monthly_logins',
    'monthly_fee',
    'total_revenue',
    'support_tickets',
    'csat_score',
    'contract_type',
    'customer_segment'
]

X = df[features].copy()
y = df['churn']

le = LabelEncoder()
for col in X.select_dtypes(include='object').columns:
    X[col] = le.fit_transform(X[col])

plt.figure()
plt.scatter(df['monthly_fee'], df['total_revenue'], alpha=0.5)
plt.title("Scatter Plot")
plt.show(block=True)

plt.figure()
sns.histplot(df['monthly_fee'], bins=20, kde=True)
plt.title("Histogram")
plt.show(block=True)

plt.figure()
sns.heatmap(X.corr(), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show(block=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

cm = confusion_matrix(y_test, pred)
plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.show(block=True)
