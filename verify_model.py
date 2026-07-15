import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

root = Path(r'c:/Users/HP/loan new')
df = pd.read_csv(root / 'loan.csv')
X = df.drop(columns=['Loan Approved'])
y = df['Loan Approved']

cat_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self Employed', 'Property Area', 'Home Ownership', 'Loan Purpose']
num_cols = ['Age', 'Applicant Income($)', 'Coapplicant Income($)', 'Loan Amount($000)', 'Loan Term(months)', 'Credit History', 'Credit Score', 'Employment Years', 'Existing Loans']

num_pipe = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
cat_pipe = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))])
pre = ColumnTransformer([('num', num_pipe, num_cols), ('cat', cat_pipe, cat_cols)])
clf = Pipeline([('pre', pre), ('rf', RandomForestClassifier(n_estimators=200, random_state=42))])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
clf.fit(X_train, y_train)
preds = clf.predict(X_test)
acc = accuracy_score(y_test, preds)
print(f'ACCURACY={acc:.4f}')
joblib.dump(clf, root/'loan_model.joblib')
