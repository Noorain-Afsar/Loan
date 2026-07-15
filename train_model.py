import pandas as pd
import joblib
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

DATA_PATH = Path('loan.csv')
MODEL_PATH = Path('loan_model.joblib')


def main():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=['Loan Approved'])
    y = df['Loan Approved']

    categorical_features = ['Gender', 'Married', 'Dependents', 'Education', 'Self Employed', 'Property Area', 'Home Ownership', 'Loan Purpose']
    numerical_features = ['Age', 'Applicant Income($)', 'Coapplicant Income($)', 'Loan Amount($000)', 'Loan Term(months)', 'Credit History', 'Credit Score', 'Employment Years', 'Existing Loans']

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )

    clf = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=200, random_state=42))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f'Accuracy: {acc:.4f}')

    joblib.dump(clf, MODEL_PATH)
    print(f'Model saved to {MODEL_PATH}')


if __name__ == '__main__':
    main()
