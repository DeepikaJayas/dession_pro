# app_taxi.py
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("random_forest_model.pkl")

# Get the feature names used in training
feature_names = list(model.feature_names_in_)

st.title("NYC Taxi Trip Price Predictor 🚖")
st.write("""
This app predicts the **trip price** based on taxi trip features.
""")

# Sidebar inputs for features
st.sidebar.header("Input Features")
user_input = {}

for feature in feature_names:
    # Assuming all features are numeric after get_dummies
    val = st.sidebar.number_input(f"{feature}", value=0)
    user_input[feature] = val

# Convert user input into DataFrame
input_df = pd.DataFrame([user_input])

# Predict button
if st.button("Predict Trip Price"):
    prediction = model.predict(input_df)
    st.success(f"Predicted Trip Price: ${prediction[0]:.2f}")

# Show feature importance (optional)
if st.checkbox("Show Feature Importances"):
    import matplotlib.pyplot as plt
    importances = model.feature_importances_
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False)
    
    st.write(importance_df)
    
    plt.figure(figsize=(10,6))
    plt.barh(importance_df["Feature"], importance_df["Importance"])
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.gca().invert_yaxis()
    st.pyplot(plt)
