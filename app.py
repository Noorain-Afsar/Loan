import streamlit as st

st.set_page_config(page_title='Loan Approval Predictor', layout='centered')
st.title('Loan Approval Prediction App')
st.write('Enter the applicant details to estimate the approval outcome.')

col1, col2 = st.columns(2)
with col1:
    Gender = st.selectbox('Gender', ['Female', 'Male'])
    Married = st.selectbox('Married', ['Yes', 'No'])
    Dependents = st.selectbox('Dependents', ['0', '1', '2', '3+'])
    Education = st.selectbox('Education', ['Graduate', 'Not Graduate'])
    Self_Employed = st.selectbox('Self Employed', ['Yes', 'No'])
    Property_Area = st.selectbox('Property Area', ['Rural', 'Semiurban', 'Urban'])
    Home_Ownership = st.selectbox('Home Ownership', ['Own', 'Mortgage', 'Rent'])
    Loan_Purpose = st.selectbox('Loan Purpose', ['Home', 'Education', 'Personal', 'Car', 'Business', 'Debt Consolidation'])
with col2:
    Age = st.number_input('Age', min_value=18, max_value=100, value=35)
    Applicant_Income = st.number_input('Applicant Income($)', min_value=0, value=5000)
    Coapplicant_Income = st.number_input('Coapplicant Income($)', min_value=0, value=1000)
    Loan_Amount = st.number_input('Loan Amount($000)', min_value=0, value=100)
    Loan_Term = st.number_input('Loan Term(months)', min_value=0, value=360)
    Credit_History = st.selectbox('Credit History', [0, 1])
    Credit_Score = st.number_input('Credit Score', min_value=300, max_value=900, value=650)
    Employment_Years = st.number_input('Employment Years', min_value=0, value=5)
    Existing_Loans = st.number_input('Existing Loans', min_value=0, value=0)

if st.button('Predict Loan Approval'):
    score = 0.0
    if Credit_History == 1:
        score += 0.35
    if Credit_Score >= 700:
        score += 0.20
    if Applicant_Income >= 5000:
        score += 0.15
    if Loan_Amount <= 150:
        score += 0.10
    if Married == 'Yes':
        score += 0.10
    if Property_Area in ['Semiurban', 'Urban']:
        score += 0.05
    if Employment_Years >= 5:
        score += 0.05

    approved = score >= 0.55
    label = 'Approved' if approved else 'Not Approved'
    st.success(f'Prediction: {label} ({int(score * 100)}% confidence)')
