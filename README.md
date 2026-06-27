# Predicting-Hotel-Cancellations-with-Machine-Learning

## 📌 Project Background
In the hospitality industry, hotel rooms are highly perishable assets—unsold inventory represents permanently lost revenue. Unpredictable booking cancellations disrupt demand forecasting, complicate dynamic pricing, and lead to costly overbooking or underutilization errors.

This project develops a machine learning-driven classification framework to predict the probability of reservation cancellations prior to guest arrival. Utilizing a comprehensive real-world dataset combining resort and city hotel booking records (**119,391 unique reservations with 31 operational attributes**), the system provides automated risk scores to stabilize revenue stream forecasting and proactive inventory management[cite: 2].

---

## 🛠️ Tech Stack & Workflow
*   **Data Exploration & Modeling:** Python (Pandas, NumPy, Scikit-Learn)
*   **Data Visualization:** Seaborn, Matplotlib
*   **Baseline Model:** Logistic Regression[cite: 2]
*   **Champion Model:** Random Forest Classifier[cite: 2]

---

## 🔍 Predictive Performance & Evaluation

Two classification architectures were evaluated using an **80-20 train-test split** on the cleaned dataset[cite: 2]:

| Evaluation Metric | Baseline Model (Logistic Regression)[cite: 2] | Advanced Champion Model (Random Forest)[cite: 2] |
| :--- | :---: | :---: |
| **Accuracy** | 95.5%[cite: 2] | **97.7%**[cite: 2] |
| **ROC AUC** | 0.83[cite: 2] | **0.98**[cite: 2] |
| **Logarithmic Loss** | 0.157[cite: 2] | **0.086**[cite: 2] |

*   **Insights:** While Logistic Regression struggled with the nuanced features ("grey areas") of the data, the **Random Forest Classifier** demonstrated excellent confidence and precision (Log Loss of 0.086), successfully capturing non-linear feature interactions[cite: 2].

---

## 💡 Strategic Business Impact & ROI

Rather than providing a rigid binary output, the model generates an explicit **cancellation risk score** (0.0 - 1.0) to enable tiered, risk-based operational workflows[cite: 2]:

*   **🔴 High-Risk Bookings (80% - 100%):** Triggers automated, polite verification emails, non-refundable discount incentives, or fills baseline targets for controlled overbooking thresholds[cite: 2].
*   **🟡 Medium-Risk Bookings (40% - 79%):** Targets personalized customer engagement campaigns to strengthen reservation follow-through[cite: 2].
*   **🟢 Low-Risk Bookings (<40%):** Identifies highly committed travelers ideal for premium upselling (spa packages, luxury room upgrades)[cite: 2].

### 💶 Financial ROI Projection
For a typical mid-sized city hotel (200 rooms, €150 ADR), preventing just **3 vacant rooms per night** using this predictive forecasting model generates **~€164,250 in recovered annual revenue** while simultaneously lowering customer displacement risks[cite: 2].

---

## 🚀 Technical Implementation & Architecture

### Data Encoding Loop
Because machine learning algorithms require numerical input data, text attributes (such as hotel and customer types) were processed through programmatic label encoding[cite: 2]:

```python
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])
