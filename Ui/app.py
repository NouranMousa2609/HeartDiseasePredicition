import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ===========================
# 1. Load trained model
# ===========================
model = joblib.load(r"D:\HeartDiseasePredicition-1\models\best_logistic_regression.pkl")

st.set_page_config(page_title="Heart Disease Prediction", layout="wide")
st.title("❤️ Heart Disease Prediction App")

st.markdown("Enter your health details below to check the risk of heart disease.")


# ===========================
# 2. User Input Form
# ===========================
with st.form("input_form"):
    thal = st.selectbox("Thal", [0, 1, 2, 3])
    cp = st.selectbox("Chest Pain (cp)", [0, 1, 2, 3])
    ca = st.selectbox("Number of Major Vessels (ca)", [0, 1, 2, 3, 4])
    sex = st.selectbox("Sex", [0, 1])  # 0 = Female, 1 = Male
    slope = st.selectbox("Slope", [0, 1, 2])
    oldpeak = st.number_input("Oldpeak", min_value=0.0, max_value=10.0, step=0.1)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
    thalach = st.number_input("Max Heart Rate (thalach)", min_value=50, max_value=250, step=1)
    exang = st.selectbox("Exercise Induced Angina (exang)", [0, 1])

    submitted = st.form_submit_button("Predict ❤️")

# Prepare input for model
if submitted:
    input_data = pd.DataFrame([{
        "thal": thal,
        "cp": cp,
        "ca": ca,
        "sex": sex,
        "slope": slope,
        "oldpeak": oldpeak,
        "fbs": fbs,
        "thalach": thalach,
        "exang": exang
    }])

    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.error(f"⚠️ High Risk of Heart Disease (Probability: {prob:.2f})")
    else:
        st.success(f"✅ Low Risk of Heart Disease (Probability: {prob:.2f})")


# ===========================
# 3. Data Visualization (Trends)
# ===========================
st.subheader("📊 Explore Heart Disease Trends")

try:
    df = pd.read_csv(r"D:\HeartDiseasePredicition-1\Data\heart_disease_dataset.csv")  # ensure you have heart.csv in the same folder as this script
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Max Heart Rate vs Oldpeak")
        fig, ax = plt.subplots()
        sns.scatterplot(x="thalach", y="oldpeak", hue="num", data=df, ax=ax)
        st.pyplot(fig)

    with col2:
        st.markdown("### Heart Disease by Sex")
        fig, ax = plt.subplots()
        sns.countplot(x="sex", hue="num", data=df, ax=ax)
        st.pyplot(fig)

except FileNotFoundError:
    st.warning("No dataset found for visualization. Please add `heart.csv`.")
