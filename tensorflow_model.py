import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier

DATA_PATH = Path('loan.csv')
MODEL_PATH = Path('loan_model_tf.joblib')


def build_model():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=['Loan Approved'])
    y = df['Loan Approved']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    cat_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self Employed', 'Property Area', 'Home Ownership', 'Loan Purpose']
    num_cols = ['Age', 'Applicant Income($)', 'Coapplicant Income($)', 'Loan Amount($000)', 'Loan Term(months)', 'Credit History', 'Credit Score', 'Employment Years', 'Existing Loans']

    numeric_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
    categorical_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))])
    preprocessor = ColumnTransformer(transformers=[('num', numeric_transformer, num_cols), ('cat', categorical_transformer, cat_cols)])

    model = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', HistGradientBoostingClassifier(random_state=42))])
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f'Accuracy: {acc:.4f}')
    joblib.dump(model, MODEL_PATH)
    print(f'Saved model to {MODEL_PATH}')


if __name__ == '__main__':
    build_model()
