# Day 10 – Machine Learning: Model Evaluation & Performance Metrics

## 📚 Today's Learning Topics

Today I learned how to evaluate Machine Learning models and measure their performance using different evaluation metrics.

### Topics Covered

1. Training Data vs Testing Data
2. Train-Test Split
3. Feature Scaling
4. Classification Model Evaluation
5. Regression Model Evaluation
6. Accuracy
7. Precision
8. Recall
9. F1-Score
10. Confusion Matrix
11. Mean Absolute Error (MAE)
12. Mean Squared Error (MSE)
13. Root Mean Squared Error (RMSE)
14. R² Score

---

# 🚀 Project 1 – Student Pass/Fail Prediction

## 1. Project Overview

The objective of this project is to build a Machine Learning model that predicts whether a student will pass or fail based on the number of hours they study.

This project uses **Logistic Regression**, a supervised Machine Learning classification algorithm.

## 2. Problem Statement

Can we predict whether a student will pass or fail based on their daily study hours?

### Input Feature (X)
- Study Hours

### Target Variable (y)
- 0 = Fail
- 1 = Pass

### Algorithm
- Logistic Regression

### Problem Type
- Supervised Learning
- Binary Classification

---

## 3. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Google Colab

---

## 4. Project Workflow

1. Import required libraries.
2. Create the student dataset.
3. Explore and understand the dataset.
4. Separate input features (X) and target (y).
5. Split data into training and testing sets.
6. Apply feature scaling.
7. Train the Logistic Regression model.
8. Predict student results.
9. Evaluate model performance.
10. Predict results for new students.

---

## 5. Machine Learning Concepts

### A. Training Data vs Testing Data

The dataset is divided into two parts:

- 80% Training Data – Used to train the model.
- 20% Testing Data – Used to evaluate the model.

### B. Feature Scaling

StandardScaler is used to standardize the input features.

It transforms the feature values so that they have approximately:
- Mean = 0
- Standard Deviation = 1

We fit the scaler only on training data to prevent data leakage.

### C. Logistic Regression

Logistic Regression is a classification algorithm used to predict categorical outcomes.

It estimates the probability of a class using the logistic function.

### D. Model Evaluation Metrics

| Metric | Description |
|---|---|
| Accuracy | Overall percentage of correct predictions |
| Precision | Correct positive predictions among predicted positives |
| Recall | Correctly identified positives among actual positives |
| F1-Score | Harmonic mean of precision and recall |
| Confusion Matrix | Shows correct and incorrect classifications |

### E. Confusion Matrix

The confusion matrix contains four outcomes:

- True Positive (TP)
- True Negative (TN)
- False Positive (FP)
- False Negative (FN)

---

## 6. Python Implementation

### Step 1 – Import Libraries

```python
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
```

### Step 2 – Create Dataset

```python
study_hours = np.array([
    1, 2, 3, 4, 5,
    6, 7, 8, 9, 10,
    1.5, 2.5, 3.5, 4.5, 5.5,
    6.5, 7.5, 8.5, 9.5, 10.5,
    2, 3, 4, 5, 6,
    7, 8, 9, 10, 11
])

results = np.array([
    0, 0, 0, 0, 1,
    1, 1, 1, 1, 1,
    0, 0, 0, 0, 1,
    1, 1, 1, 1, 1,
    0, 0, 0, 1, 1,
    1, 1, 1, 1, 1
])

df = pd.DataFrame({
    "Study_Hours": study_hours,
    "Result": results
})

print(df.head())
```

### Step 3 – Separate X and y

```python
X = df[["Study_Hours"]]
y = df["Result"]
```

### Step 4 – Train-Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
```

### Step 5 – Feature Scaling

```python
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

### Step 6 – Train Model

```python
model = LogisticRegression()

model.fit(X_train_scaled, y_train)
```

### Step 7 – Make Predictions

```python
y_pred = model.predict(X_test_scaled)

print(y_pred)
```

### Step 8 – Evaluate Model

```python
print("Accuracy:", accuracy_score(y_test, y_pred))

print("Precision:", precision_score(y_test, y_pred))

print("Recall:", recall_score(y_test, y_pred))

print("F1 Score:", f1_score(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print(classification_report(y_test, y_pred))
```

### Step 9 – Predict New Student Results

```python
new_student = pd.DataFrame({
    "Study_Hours": [2.5, 5.5, 8.0]
})

new_student_scaled = scaler.transform(new_student)

predictions = model.predict(new_student_scaled)

for hours, prediction in zip(
    new_student["Study_Hours"],
    predictions
):
    result = "Pass" if prediction == 1 else "Fail"

    print(f"{hours} study hours: {result}")
```

---

## 7. Key Learnings

Through this project, I learned:

- How to split data into training and testing sets.
- How to apply feature scaling.
- How to train a Logistic Regression model.
- How to make predictions using unseen data.
- How to calculate classification evaluation metrics.
- How to interpret a confusion matrix.
- How to evaluate machine learning model performance.

## 8. Project Limitations

- The dataset is small and artificially created.
- Study hours are the only input feature.
- Passing is determined using simplified labels.
- Real student performance depends on many factors.

The project is intended for learning and demonstration, not real student assessment.

---

## 9. Conclusion

Today I learned that building a Machine Learning model is not enough. We must also evaluate its performance to understand how well it predicts unseen data.

I practiced classification and learned important evaluation metrics such as Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.

**Day 10 Completed – Machine Learning Journey 🚀**

---

## 📅 Next Learning Topic

**Day 11 – Overfitting and Underfitting**

Upcoming concepts:
- Overfitting
- Underfitting
- Bias and Variance
- Regularization
- Model Generalization

