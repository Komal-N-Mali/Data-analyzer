import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

st.title("🔍 Smart Data Analyzer")

# Upload dataset
file = st.file_uploader("Upload CSV file", type=["csv"])

if file is not None:
    df = pd.read_csv(file)

    st.write("### Dataset Preview")
    st.write(df.head())

    # -------------------------------
    # 📊 Statistics
    # -------------------------------
    st.write("## 📊 Statistical Summary")
    st.write(df.describe())

    # -------------------------------
    # 📈 Probability
    # -------------------------------
    st.write("## 📈 Probability Analysis")

    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    col = st.selectbox("Select column for probability", numeric_cols)

    threshold = st.slider("Select threshold", int(df[col].min()), int(df[col].max()), int(df[col].mean()))

    prob = (df[col] > threshold).mean()

    st.write(f"Probability of {col} > {threshold} is: {prob:.2f}")

    # -------------------------------
    # 🔗 Similarity (Dot Product)
    # -------------------------------
    st.write("## 🔗 Similarity Analysis")

    row1 = st.selectbox("Select Row 1", df.index)
    row2 = st.selectbox("Select Row 2", df.index)

    vec1 = df.loc[row1, numeric_cols].values
    vec2 = df.loc[row2, numeric_cols].values

    similarity = np.dot(vec1, vec2)

    st.write(f"Dot Product (Similarity): {similarity}")

    # -------------------------------
    # 📊 Visualization
    # -------------------------------
    st.write("## 📊 Comparison Chart")

    fig, ax = plt.subplots()
    ax.bar(numeric_cols, vec1, alpha=0.6, label="Row 1")
    ax.bar(numeric_cols, vec2, alpha=0.6, label="Row 2")
    ax.legend()

    st.pyplot(fig)