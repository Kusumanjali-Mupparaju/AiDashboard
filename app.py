import streamlit as st
import pandas as pd
import plotly.express as px

# ---------------- PAGE SETUP ----------------
st.set_page_config(page_title="Titanic AI Dashboard", layout="wide")

st.title("🚢 Titanic AI Dashboard")
st.write("Interactive analysis of Titanic dataset")

# ---------------- LOAD DATA ----------------
df = pd.read_csv("train.csv")

# ---------------- DATA CLEANING ----------------
df["Age"].fillna(df["Age"].median(), inplace=True)
df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

# ---------------- SIDEBAR FILTERS ----------------
st.sidebar.header("Filters")

gender = st.sidebar.selectbox("Gender", ["All"] + list(df["Sex"].unique()))
pclass = st.sidebar.selectbox("Passenger Class", ["All"] + sorted(df["Pclass"].unique()))
embarked = st.sidebar.selectbox("Embarked", ["All"] + list(df["Embarked"].unique()))

filtered_df = df.copy()

if gender != "All":
    filtered_df = filtered_df[filtered_df["Sex"] == gender]

if pclass != "All":
    filtered_df = filtered_df[filtered_df["Pclass"] == pclass]

if embarked != "All":
    filtered_df = filtered_df[filtered_df["Embarked"] == embarked]

# ---------------- DATA OVERVIEW ----------------
st.subheader("📊 Dataset Overview")
st.dataframe(filtered_df.head())

st.write("Rows:", filtered_df.shape[0])
st.write("Columns:", filtered_df.shape[1])

# ---------------- KPIs ----------------
st.subheader("📌 Key Metrics")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Passengers", filtered_df.shape[0])
col2.metric("Survival Rate", f"{filtered_df['Survived'].mean()*100:.2f}%")
col3.metric("Average Age", f"{filtered_df['Age'].mean():.1f}")
col4.metric("Average Fare", f"${filtered_df['Fare'].mean():.2f}")

# ---------------- VISUAL 1 ----------------
st.subheader("1. Survival Distribution")

fig1 = px.pie(filtered_df, names="Survived")
st.plotly_chart(fig1, use_container_width=True)

# ---------------- VISUAL 2 ----------------
st.subheader("2. Survival by Gender")

fig2 = px.bar(filtered_df, x="Sex", color="Survived")
st.plotly_chart(fig2, use_container_width=True)

# ---------------- VISUAL 3 ----------------
st.subheader("3. Survival by Class")

fig3 = px.bar(filtered_df, x="Pclass", color="Survived")
st.plotly_chart(fig3, use_container_width=True)

# ---------------- VISUAL 4 ----------------
st.subheader("4. Age Distribution")

fig4 = px.histogram(filtered_df, x="Age", nbins=30)
st.plotly_chart(fig4, use_container_width=True)

# ---------------- VISUAL 5 ----------------
st.subheader("5. Fare Distribution")

fig5 = px.box(filtered_df, y="Fare")
st.plotly_chart(fig5, use_container_width=True)

# ---------------- INSIGHTS ----------------
st.subheader("📈 Insights")

st.success("""
- Women had higher survival rate
- First class passengers survived more
- Younger passengers had better survival chances
- Fare affects survival probability
""")