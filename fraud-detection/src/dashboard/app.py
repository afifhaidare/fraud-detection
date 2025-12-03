"""Streamlit dashboard stub for fraud analytics."""
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title='Fraud Analytics Dashboard', layout='wide')

st.title('Fraud Analytics Dashboard (Prototype)')

uploaded = st.file_uploader('Upload sample CSV (processed)', type=['csv','parquet'])
if uploaded is not None:
    if str(uploaded).endswith('.parquet') or uploaded.type == 'application/octet-stream':
        df = pd.read_parquet(uploaded)
    else:
        df = pd.read_csv(uploaded)
    st.sidebar.header('Filters')
    if 'is_fraud' in df.columns:
        st.metric('Fraud Rate', f"{df['is_fraud'].mean():.4f}")
    st.dataframe(df.head())

    if 'fraud_probability' in df.columns:
        fig = px.histogram(df, x='fraud_probability', nbins=50, title='Fraud Probability Distribution')
        st.plotly_chart(fig, use_container_width=True)
