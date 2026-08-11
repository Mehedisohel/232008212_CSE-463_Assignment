# Bank Marketing Prediction using Logistic Regression

## Overview

This project uses **Machine Learning classification** to predict whether a bank customer will subscribe to a **term deposit**.

The project uses the **Bank Marketing dataset** and builds a **Logistic Regression** classification model.

The target variable is:

```text
y
```

where:

```text
no  → 0
yes → 1
```

The complete workflow includes data loading, dataset inspection, target encoding, feature identification, preprocessing, train-test splitting, Logistic Regression training, prediction, probability estimation, accuracy evaluation, confusion matrix visualization, and prediction for a new customer.

---

## Objective

The main objective is to predict whether a customer will subscribe to a bank term deposit based on customer and campaign-related information.

The model learns relationships between features such as:

* Age
* Job
* Marital status
* Education
* Account balance
* Housing loan
* Personal loan
* Contact method
* Campaign information
* Previous campaign outcome

and the final subscription decision.

---

# Dataset

The notebook loads the dataset from Google Drive:

```text
/content/drive/MyDrive/bank-data/bank-full.csv
```

The CSV file is separated using `;`.

```python
df = pd.read_csv(file_path, sep=";")
```

The notebook then examines:

* Dataset shape
* Column names
* Data types
* Missing values
* Target distribution

---

# Target Variable

The target column is:

```text
y
```

It originally contains:

```text
no
yes
```

The notebook converts these values into numerical labels:

```python
df["y"] = df["y"].map({
    "no": 0,
    "yes": 1
})
```

Therefore:

```text
No subscription  → 0
Subscription     → 1
```

---

# Features and Target

The target variable is separated from the input features:

```python
X = df.drop("y", axis=1)
y = df["y"]
```

Where:

* `X` contains the customer features
* `y` contains the subscription labels

---

# Feature Types

The notebook automatically separates the features into:

### Categorical Features

Columns containing text/object values are identified using:

```python
categorical_cols = X.select_dtypes(
    include=["object"]
).columns
```

### Numerical Features

Numerical columns are identified using:

```python
numerical_cols = X.select_dtypes(
    exclude=["object"]
).columns
```

This allows numerical and categorical features to be processed differently.

---

# Data Preprocessing

A `ColumnTransformer` is used to preprocess the dataset.

## Numerical Features

Numerical features are standardized using:

```python
StandardScaler()
```

Standardization transforms numerical features so that they are placed on a comparable scale.

## Categorical Features

Categorical features are converted into numerical representations using:

```python
OneHotEncoder(handle_unknown="ignore")
```

One-hot encoding creates separate binary features for the different categorical values.

The preprocessing pipeline is:

```text
Numerical Features
        ↓
StandardScaler

Categorical Features
        ↓
OneHotEncoder
```

These transformations are combined using `ColumnTransformer`.

---

# Train-Test Split

The dataset is divided into:

* **80% training data**
* **20% testing data**

using:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

### Stratification

The split uses:

```python
stratify=y
```

This helps preserve the distribution of the target classes in both training and testing datasets.

The random state is:

```text
42
```

which makes the split reproducible.

---

# Applying Preprocessing

The preprocessing pipeline is fitted only on the training data:

```python
X_train_processed = preprocessor.fit_transform(X_train)
```

The same fitted preprocessing pipeline is then applied to the test data:

```python
X_test_processed = preprocessor.transform(X_test)
```

This prevents information from the test set from being used when learning the preprocessing parameters.

---

# Machine Learning Model

The project uses:

```text
Logistic Regression
```

The model is created using:

```python
model = LogisticRegression(
    max_iter=1000,
    random_state=42
)
```

### Parameters

| Parameter          | Value               |
| ------------------ | ------------------- |
| Model              | Logistic Regression |
| Maximum Iterations | 1000                |
| Random State       | 42                  |

---

# Why Logistic Regression?

Logistic Regression is suitable for this problem because the target has two possible outcomes:

```text
0 → No subscription
1 → Subscription
```

The model estimates the probability that a customer belongs to the positive class.

The probability can be used to determine whether the customer is likely to subscribe to the term deposit.

---

# Model Training

The Logistic Regression model is trained using the processed training data:

```python
model.fit(X_train_processed, y_train)
```

The model learns the relationship between the customer features and the target variable.

---

# Making Predictions

After training, predictions are made on the test dataset:

```python
y_pred = model.predict(X_test_processed)
```

The predicted values are:

```text
0 → No
1 → Yes
```

---

# Prediction Probabilities

The notebook also calculates class probabilities using:

```python
y_probability = model.predict_proba(X_test_processed)
```

This provides the estimated probability for each class.

For example:

```text
Class 0 probability → Probability of No
Class 1 probability → Probability of Yes
```

The probability of subscription can therefore be used as an additional measure of customer likelihood.

---

# Model Evaluation

The notebook evaluates the model using:

* Accuracy
* Confusion Matrix

---

## Accuracy

Accuracy is calculated using:

```python
accuracy = accuracy_score(y_test, y_pred)
```

and displayed using:

```python
print("Accuracy:", accuracy)
```

Accuracy represents the proportion of test samples that were correctly classified.

---

# Confusion Matrix

The confusion matrix is calculated using:

```python
cm = confusion_matrix(y_test, y_pred)
```

The matrix represents:

```text
                  Predicted
                No       Yes

Actual No       TN       FP

Actual Yes      FN       TP
```

Where:

* **TN** = True Negative
* **FP** = False Positive
* **FN** = False Negative
* **TP** = True Positive

---

# Confusion Matrix Visualization

The confusion matrix is visualized using Seaborn:

```python
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No", "Yes"],
    yticklabels=["No", "Yes"]
)
```

The visualization makes it easier to understand the model's classification performance.

---

# Predicting a New Customer

The notebook also demonstrates how the trained model can be used to make a prediction for a completely new customer.

A sample customer is created using:

```python
new_customer = pd.DataFrame({
    "age": [35],
    "job": ["management"],
    "marital": ["married"],
    "education": ["tertiary"],
    "default": ["no"],
    "balance": [1500],
    "housing": ["yes"],
    "loan": ["no"],
    "contact": ["cellular"],
    "day": [10],
    "month": ["may"],
    "duration": [300],
    "campaign": [1],
    "pdays": [-1],
    "previous": [0],
    "poutcome": ["unknown"]
})
```

The new customer's data is passed through the **same preprocessing pipeline**:

```python
new_customer_processed = preprocessor.transform(new_customer)
```

The trained model then makes a prediction:

```python
prediction = model.predict(new_customer_processed)
```

---

# Subscription Probability for New Customer

The probability that the new customer subscribes is obtained using:

```python
probability = model.predict_proba(
    new_customer_processed
)[0][1]
```

The result is displayed as:

```text
Prediction: Yes/No
Probability of subscription: ...
```

The `[0][1]` selects the probability associated with the positive class:

```text
1 → Yes
```

---

# Complete Machine Learning Workflow

```text
Bank Marketing Dataset
        ↓
Load CSV
        ↓
Explore Dataset
        ↓
Check Missing Values
        ↓
Check Target Distribution
        ↓
Encode Target
        ↓
Separate X and y
        ↓
Identify Numerical/Categorical Features
        ↓
80/20 Stratified Train-Test Split
        ↓
       ┌───────────────────────┐
       │                       │
Numerical Features      Categorical Features
       │                       │
       ▼                       ▼
StandardScaler          OneHotEncoder
       │                       │
       └───────────┬───────────┘
                   ↓
          ColumnTransformer
                   ↓
          Logistic Regression
                   ↓
                Training
                   ↓
             Test Prediction
                   ↓
        ┌──────────┴──────────┐
        ↓                     ↓
     Accuracy          Confusion Matrix
        │
        ↓
  New Customer Prediction
        │
        ↓
Subscription Probability
```

---

# Technologies Used

```text
Python
Pandas
NumPy
Scikit-learn
Matplotlib
Seaborn
Google Colab
Google Drive
```

---

# Project Structure

```text
Bank-Marketing/
│
├── Bank Marketing Problem.ipynb
├── README.md
└── dataset/
    └── bank-full.csv
```

---

# Key Concepts Demonstrated

This project demonstrates several important machine learning concepts:

* Binary classification
* Logistic Regression
* Train-test splitting
* Stratified sampling
* Feature preprocessing
* Standardization
* One-hot encoding
* ColumnTransformer
* Model prediction
* Probability prediction
* Accuracy evaluation
* Confusion matrix
* New data prediction

---

# Conclusion

This project implements a complete **binary classification pipeline for bank marketing prediction** using Logistic Regression.

The workflow starts with raw customer data and performs preprocessing for both numerical and categorical features. The processed data is then used to train a Logistic Regression model.

The model is evaluated using accuracy and a confusion matrix, and the trained model is also used to predict whether a new customer is likely to subscribe to a term deposit.

This project demonstrates how a traditional machine learning classification model can be developed from raw tabular data through preprocessing, training, evaluation, and real-world prediction.
