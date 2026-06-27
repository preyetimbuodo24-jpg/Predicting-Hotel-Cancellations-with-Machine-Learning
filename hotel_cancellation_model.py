import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report

df = pd.read_csv('hotel_bookings.csv')
df.head()

df = df.dropna()

le = LabelEncoder()

for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])

X = df.drop('is_canceled', axis=1)
y = df['is_canceled']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)

y_pred_log = log_model.predict(X_test)
y_prob_log = log_model.predict_proba(X_test)[:,1]

rf_model = RandomForestClassifier()
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)
y_prob_rf = rf_model.predict_proba(X_test)[:,1]

print("Logistic Regression")
print("Accuracy:", accuracy_score(y_test, y_pred_log))
print("ROC AUC:", roc_auc_score(y_test, y_prob_log))
print(confusion_matrix(y_test, y_pred_log))

from sklearn.metrics import log_loss

y_prob_log = log_model.predict_proba(X_test)
logloss_log = log_loss(y_test, y_prob_log)

print("Log Loss (Logistic Regression):", logloss_log)

log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)

y_pred_log = log_model.predict(X_test)
y_prob_log = log_model.predict_proba(X_test)[:,1]

rf_model = RandomForestClassifier()
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)y_prob_rf = rf_model.predict_proba(X_test)
logloss_rf = log_loss(y_test, y_prob_rf)

print("Log Loss (Random Forest):", logloss_rf)
y_prob_rf = rf_model.predict_proba(X_test)[:,1]

print("Logistic Regression")
print("Accuracy:", accuracy_score(y_test, y_pred_log))
print("ROC AUC:", roc_auc_score(y_test, y_prob_log))
print(confusion_matrix(y_test, y_pred_log))

from sklearn.metrics import log_loss

y_prob_log = log_model.predict_proba(X_test)
logloss_log = log_loss(y_test, y_prob_log)

print("Random Forest")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("ROC AUC:", roc_auc_score(y_test, y_prob_rf))
print(confusion_matrix(y_test, y_pred_rf))

import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred_log)

sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

y_prob_log = log_model.predict_proba(X_test)[:,1]
y_prob_rf = rf_model.predict_proba(X_test)[:,1]

from sklearn.metrics import roc_curve

fpr_log, tpr_log, _ = roc_curve(y_test, y_prob_log)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)

plt.plot(fpr_log, tpr_log, label="Logistic Regression")
plt.plot(fpr_rf, tpr_rf, label="Random Forest")

plt.plot([0,1], [0,1], linestyle='--')  # random baseline

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()

plt.show()
print("Log Loss (Logistic Regression):", logloss_log)

df['reservation_status_date'] = pd.to_datetime(df['reservation_status_date'])

import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(x='is_canceled', data=df)

plt.title("Distribution of Booking Cancellations")
plt.xlabel("Cancellation Status (0 = Not Cancelled, 1 = Cancelled)")
plt.ylabel("Number of Bookings")

plt.show()

df['is_canceled'].value_counts(normalize=True) * 100

sns.countplot(x='hotel', hue='is_canceled', data=df)

plt.title("Cancellation Distribution by Hotel Type")
plt.show()

plt.figure(figsize=(14,10))

numeric_df = df.select_dtypes(include=['int64','float64'])

corr = numeric_df.corr()

sns.heatmap(corr, cmap='coolwarm')

plt.title("Correlation Heatmap")
plt.show()

corr['is_canceled'].sort_values(ascending=False)

sns.boxplot(x='is_canceled', y='lead_time', data=df)

plt.title("Lead Time vs Cancellation")
plt.show()

sns.boxplot(x='is_canceled', y='adr', data=df)
plt.title("Average Daily Rate vs Cancellation")
plt.show()

sns.countplot(x='market_segment', hue='is_canceled', data=df)

plt.xticks(rotation=45)
plt.title("Market Segment vs Cancellation")
plt.show()

cols = ['lead_time','adr','stays_in_week_nights','previous_cancellations']

for col in cols:
    sns.boxplot(x=df[col])
    plt.title(f"Outliers in {col}")
    plt.show()

Q1 = df[cols].quantile(0.25)
Q3 = df[cols].quantile(0.75)

IQR = Q3 - Q1

outliers = ((df[cols] < (Q1 - 1.5 * IQR)) |
            (df[cols] > (Q3 + 1.5 * IQR)))

outliers.sum()

sns.countplot(x='arrival_date_month', hue='is_canceled', data=df)

plt.xticks(rotation=45)
plt.title("Monthly Cancellation Trends")
plt.show()
