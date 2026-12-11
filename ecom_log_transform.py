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
num_cols = X.select_dtypes(include=np.number).columns.tolist()
cat_cols = X.select_dtypes(include='str').columns.tolist()

# Train test split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Highly right skewed columns
skewed_cols = ['Session_Duration_Min','Pages_Viewed','Cart_Value_INR','Discount_Percent','Days_Since_Last_Visit']

# Preprocessing
from sklearn.pipeline import Pipeline

# Numerical Preprocessing
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder, FunctionTransformer

log_pipeline = Pipeline([
    ('imputer',SimpleImputer(strategy='median')),
    ('log',FunctionTransformer(np.log1p)),
    ('scaler',RobustScaler())
])

other_num_cols = [c for c in num_cols if c not in skewed_cols]
other_num_cols

other_pipeline = Pipeline([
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
    ('log_num', log_pipeline, skewed_cols),
    ('other_num', other_pipeline, other_num_cols),
    ('cat', cat_pipeline, cat_cols)
])

# Complete ML Pipeline
from sklearn.linear_model import LogisticRegression

model_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=2000, solver='lbfgs'))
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
    'ecom_purchase_model_log.pkl'
)

print("Model exported successfully!")