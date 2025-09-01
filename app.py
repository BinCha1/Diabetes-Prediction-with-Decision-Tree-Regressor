import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ---------------------------
# Page Configuration
# ---------------------------
st.set_page_config(page_title="Diabetes Prediction - Decision Tree",
                   layout="wide")

st.title("🩺 Diabetes Progression Prediction with Decision Tree")
st.markdown("""
This app demonstrates the use of **Decision Tree Regressor** on the Diabetes dataset from `scikit-learn`.  
We will:
- Explore the dataset  
- Train a baseline Decision Tree model  
- Tune hyperparameters with GridSearchCV  
- Evaluate model performance  
- Visualize the final decision tree  
- Predict new diabetes progression values for custom input
""")

# ---------------------------
# Load Dataset
# ---------------------------
diabetes = load_diabetes()
df = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
target = diabetes.target

st.subheader("📊 Dataset Preview")
st.write(df.head())
st.write(f"**Shape:** {df.shape}")

# ---------------------------
# Train-Test Split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df, target, test_size=0.3, random_state=42
)

# ---------------------------
# Sidebar Controls
# ---------------------------
st.sidebar.header("🔧 Model Configuration")
show_corr = st.sidebar.checkbox("Show Correlation Heatmap", True)
tune_model = st.sidebar.checkbox("Perform Hyperparameter Tuning", True)

# ---------------------------
# EDA - Correlation Heatmap
# ---------------------------
if show_corr:
    st.subheader("🔎 Feature Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(X_train.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    st.pyplot(fig)

# ---------------------------
# Baseline Model
# ---------------------------
st.subheader("🌱 Baseline Decision Tree Model")

baseline_model = DecisionTreeRegressor(random_state=42)
baseline_model.fit(X_train, y_train)
y_pred_baseline = baseline_model.predict(X_test)

col1, col2, col3 = st.columns(3)
col1.metric("R² Score", f"{r2_score(y_test, y_pred_baseline):.3f}")
col2.metric("MAE", f"{mean_absolute_error(y_test, y_pred_baseline):.3f}")
col3.metric("MSE", f"{mean_squared_error(y_test, y_pred_baseline):.3f}")

# ---------------------------
# Hyperparameter Tuning
# ---------------------------
if tune_model:
    st.subheader("⚙️ Hyperparameter Tuning with GridSearchCV")

    param_grid = {
        'criterion': ['squared_error', 'friedman_mse', 'absolute_error'],
        'splitter': ['best', 'random'],
        'max_depth': [2, 4, 6, 10, 15, 20],
        'max_features': ['sqrt', 'log2']
    }

    with st.spinner("Running GridSearchCV..."):
        grid_search = GridSearchCV(
            estimator=DecisionTreeRegressor(random_state=42),
            param_grid=param_grid,
            cv=5,
            scoring='neg_mean_squared_error',
            n_jobs=-1
        )
        grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)

    st.write("**Best Parameters:**", grid_search.best_params_)

    col1, col2, col3 = st.columns(3)
    col1.metric("R² Score", f"{r2_score(y_test, y_pred):.3f}")
    col2.metric("MAE", f"{mean_absolute_error(y_test, y_pred):.3f}")
    col3.metric("MSE", f"{mean_squared_error(y_test, y_pred):.3f}")

    # Decision Tree Visualization
    st.subheader("🌳 Visualize Tuned Decision Tree")
    fig, ax = plt.subplots(figsize=(16, 10))
    plot_tree(best_model, filled=True, feature_names=df.columns, ax=ax)
    st.pyplot(fig)
else:
    best_model = baseline_model  # If not tuned, use baseline

# ---------------------------
# Predict New Data
# ---------------------------
st.subheader("📝 Predict Diabetes Progression for New Data")
st.markdown("Enter feature values below to predict diabetes progression:")

with st.form(key="predict_form"):
    input_data = {}
    for feature in df.columns:
        # Using number_input for each feature
        input_data[feature] = st.number_input(
            f"{feature}", float(df[feature].min()), float(df[feature].max()), float(df[feature].mean())
        )

    submit_button = st.form_submit_button(label="Predict")

if submit_button:
    input_df = pd.DataFrame([input_data])
    prediction = best_model.predict(input_df)[0]
    st.success(f"Predicted Diabetes Progression Value: **{prediction:.2f}**")
