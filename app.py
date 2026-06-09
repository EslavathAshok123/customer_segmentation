import streamlit as st
import pandas as pd
from sklearn.cluster import KMeans
import plotly.express as px

st.title("Customer Segmentation Dashboard")

df = pd.read_csv("customers.csv")

st.subheader("Customer Data")
st.dataframe(df)

X = df[['Income', 'SpendingScore']]

kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)

st.subheader("Customer Segments")

fig = px.scatter(
    df,
    x="Income",
    y="SpendingScore",
    color="Cluster",
    hover_data=["Age"],
    title="Customer Segmentation"
)

st.plotly_chart(fig)

st.subheader("Segment Summary")

summary = df.groupby("Cluster").mean(numeric_only=True)

st.dataframe(summary)