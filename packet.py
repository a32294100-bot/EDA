import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ---------------------------
# 🎨 PAGE SETTINGS
# ---------------------------
st.set_page_config(page_title="Student Analysis", layout="wide")

st.markdown("""
# 🎓 Student Performance Analysis System
### 📊 EDA + 🤖 Machine Learning Dashboard
""")

# ---------------------------
# 📂 LOAD DATA
# ---------------------------
file_path = r"C:\Users\SRI14\Downloads\student_dataset_10000.xlsx"
df = pd.read_excel(file_path)

# ---------------------------
# 🧹 DATA CLEANING (IMPORTANT FIX)
# ---------------------------
if "Student_ID" in df.columns:
    df = df.drop(columns=["Student_ID"])

# ---------------------------
# 📊 DATA PREVIEW
# ---------------------------
st.write("## 📊 Dataset Preview")
st.dataframe(df.head())

# ---------------------------
# 🔍 EDA SECTION
# ---------------------------
st.write("## 🔍 Exploratory Data Analysis")

col1, col2 = st.columns(2)

# 🎻 Violin Plot
with col1:
    st.write("### 🎻 GPA Distribution by English Proficiency")
    fig, ax = plt.subplots()
    sns.violinplot(x="English_Proficiency", y="GPA", data=df, ax=ax)
    st.pyplot(fig)

# 📊 Bar Plot
with col2:
    st.write("### 📊 Average GPA by Year of Study")
    fig, ax = plt.subplots()
    sns.barplot(x="Year_of_Study", y="GPA", data=df, ax=ax)
    st.pyplot(fig)

# 📈 Line Plot
col3, col4 = st.columns(2)

with col3:
    st.write("### 📈 Study Hours vs GPA Trend")
    fig, ax = plt.subplots()
    sns.lineplot(x="Study_Hours", y="GPA", data=df, ax=ax)
    st.pyplot(fig)

# 📉 Regression Plot
with col4:
    st.write("### 📉 Regression: Study Hours vs GPA")
    fig, ax = plt.subplots()
    sns.regplot(x="Study_Hours", y="GPA", data=df, ax=ax)
    st.pyplot(fig)

# 🔥 Heatmap (FIXED)
st.write("### 🔥 Correlation Heatmap")
fig, ax = plt.subplots()

numeric_df = df.select_dtypes(include=['number'])
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", ax=ax)

st.pyplot(fig)

# 📦 Box Plot
st.write("### 📦 GPA Distribution by Year")
fig, ax = plt.subplots()
sns.boxplot(x="Year_of_Study", y="GPA", data=df, ax=ax)
st.pyplot(fig)

# ---------------------------
# 🤖 MACHINE LEARNING
# ---------------------------
st.write("## 🤖 Machine Learning Model")

X = df[['Year_of_Study', 'Lecture_Understanding', 'English_Proficiency', 'Study_Hours']]
y = df['GPA']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = RandomForestRegressor()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Metrics
st.write("### 📈 Model Performance")
st.write("R2 Score:", round(r2_score(y_test, y_pred), 3))
st.write("MSE:", round(mean_squared_error(y_test, y_pred), 3))



# ---------------------------
# 🎯 PREDICTION UI
# ---------------------------
st.sidebar.header("🎯 Enter Student Details")

year = st.sidebar.slider("Year of Study", 1, 4, 1)
lecture = st.sidebar.slider("Lecture Understanding", 1, 10, 5)
english = st.sidebar.slider("English Proficiency", 1, 10, 5)
study = st.sidebar.slider("Study Hours", 0, 12, 4)

st.write("## 🎯 Predict GPA")

if st.button("Predict GPA"):
    pred = model.predict([[year, lecture, english, study]])
    st.success(f"🎓 Predicted GPA: {pred[0]:.2f}")