import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Loading data set
df = pd.read_csv('data/ecom_purchase_data.csv')

# Removing Customer ID column
df = df.drop(columns=['Customer_ID'])

# Splitting X and y
X = df.drop(columns=['Purchase'])
y = df['Purchase']

# Num and Cat cols
num_cols = X.select_dtypes(include=np.number).columns
cat_cols = X.select_dtypes(include='str').columns

# Train test split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Preprocessing
from sklearn.pipeline import Pipeline

# Numerical Preprocessing
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder

num_pipeline = Pipeline([
    ('imputer',SimpleImputer(strategy='median')),
    ('scaler',RobustScaler())
])

# Categorical Preprocessing
cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

# Combine Preprocessing
from sklearn.compose import ColumnTransformer

preprocessor = ColumnTransformer([
    ('num', num_pipeline, num_cols),
    ('cat', cat_pipeline, cat_cols)
])

# Complete ML Pipeline
from sklearn.linear_model import LogisticRegression

model_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000))
])

# Training the model
model_pipeline.fit(X_train,y_train)

# Predictions
y_pred = model_pipeline.predict(X_test)
y_prob = model_pipeline.predict_proba(X_test)[:,1]

# Evaluation
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_auc_score
)

y_train_pred = model_pipeline.predict(X_train)
print('Train Accuracy:', accuracy_score(y_train,y_train_pred))

print('Test Accuracy:', accuracy_score(y_test,y_pred))
print('ROC_AUC:', roc_auc_score(y_test,y_prob))

print('Classification Report')
print(classification_report(y_test, y_pred))

print('Confusion Matrix')
print(confusion_matrix(y_test,y_pred))


# Exporting the model
import joblib

joblib.dump(
    model_pipeline,
    'ecom_purchase_model_baseline.pkl'
)

print("Model exported successfully!")