import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from src.orchestrator import run_analysis
import os

# Page Config
st.set_page_config(page_title="Banking Fraud Analytics", layout="wide")

# Styling
st.markdown("""
<style>
.main { background-color: #f5f7f9; }
.stMetric { background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
</style>
""", unsafe_allow_html=True)

st.title("🛡️ GenAI-Powered Banking Fraud Analytics")
st.markdown("### Production-Grade Risk Analysis Dashboard")

# Load Data
@st.cache_data
def load_data():
    if os.path.exists('data/features.csv'):
        return pd.read_csv('data/features.csv')
    return pd.DataFrame()

df = load_data()

if df.empty:
    st.warning("No data found. Please run the data pipeline first.")
    st.stop()

# Header Metrics
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Transactions", len(df))
with col2:
    fraud_count = df['is_fraud'].sum()
    st.metric("Fraud Cases", fraud_count, delta=f"{fraud_count/len(df):.2%}", delta_color="inverse")
with col3:
    st.metric("High Risk Merchants", df[df['note_risk_flag'] == 1]['merchant'].nunique())
with col4:
    st.metric("Avg Tx Amount", f"${df['amount'].mean():.2f}")

# Visualization Section
col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("Transaction Distribution & Fraud Clusters")
    
    # Check for PCA results
    if os.path.exists('data/reduced_features.csv'):
        reduced_df = pd.read_csv('data/reduced_features.csv')
        reduced_df['is_fraud'] = df['is_fraud']
        fig = px.scatter(reduced_df, x='PC1', y='PC2', color='is_fraud', 
                         title="2D PCA: Fraud vs Non-Fraud Clusters",
                         color_continuous_scale='RdYlGn_r', template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
    else:
        # Fallback to high-level stats
        fig = px.histogram(df, x="amount", color="is_fraud", barmode="overlay",
                           title="Amount Distribution by Fraud Label")
        st.plotly_chart(fig, use_container_width=True)

with col_right:
    st.subheader("Category Risk Profile")
    risk_df = df.groupby('category')['is_fraud'].mean().reset_index()
    fig_risk = px.bar(risk_df, x='category', y='is_fraud', color='is_fraud',
                      title="Fraud Rate by Category")
    st.plotly_chart(fig_risk, use_container_width=True)

# GenAI Investigation Section
st.divider()
st.subheader("🤖 GenAI Fraud Investigator (LangGraph Orchestrated)")

selected_tx = st.selectbox("Select a Transaction to Investigate", df['transaction_id'].head(20))

if st.button("Run Deep Analysis"):
    tx_data = df[df['transaction_id'] == selected_tx].iloc[0].to_dict()
    
    with st.spinner("Agent thinking..."):
        result = run_analysis(selected_tx, tx_data)
        
    res_col1, res_col2 = st.columns([1, 2])
    with res_col1:
        st.info(f"**Risk Level:** {result['risk_level']}")
        st.write(f"**ML Probability:** {result['ml_probability']:.2f}")
    with res_col2:
        st.success("**GenAI Reasoning:**")
        st.write(result['genai_reasoning'])
    
    st.text_area("Full Pipeline Report", result['report'], height=150)

# Footer
st.sidebar.markdown("---")
st.sidebar.info("Built with LangGraph, MLflow, and Streamlit.")
st.sidebar.markdown("**Environment Status:** Pre-configured for Portfolio Preview.")
