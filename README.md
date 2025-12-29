# 🏦 Hybrid AI Banking Fraud Analytics: LangGraph & MLflow

[![Python 3.14+](https://img.shields.io/badge/python-3.14+-blue.svg)](https://www.python.org/downloads/)
[![MLOps](https://img.shields.io/badge/MLOps-MLflow-orange.svg)](https://mlflow.org/)
[![LLM Orchestration](https://img.shields.io/badge/Agentic-LangGraph-green.svg)](https://langchain-ai.github.io/langgraph/)

A production-grade, hybrid intelligence system designed for enterprise banking (UBS-style) risk environments. This system orchestrates **Random Forest Classifiers**, **Few-Shot LLM Reasoning**, and **Dimensionality Reduction** to detect complex fraud patterns at scale.

## 🌟 High-Impact Features
- **Hybrid Detection Engine**: Combines the precision of traditional ML (Random Forest) with the deep reasoning of GenAI (GPT-4 via LangGraph).
- **Synthetic Data Strategy**: Uses a custom **Privacy-by-Design** generator to simulate 20,000+ transactions without exposing sensitive PII.
- **Agentic Workflow**: Managed by **LangGraph**, providing a structured state machine for automated risk consolidation.
- **Full MLOps Lifecycle**: Seamless experiment tracking, parameter logging, and model versioning via **MLflow**.
- **Intuitive Visual Analytics**: 2D PCA cluster analysis and risk heatmaps integrated into a responsive **Streamlit** dashboard.

## Project Structure
- `src/`: Core logic scripts (Data Gen, Features, ML, Orchestrator).
- `data/`: Processed datasets and reduced feature sets.
- `models/`: MLflow model artifacts.
- `app.py`: Main Streamlit dashboard.
- `requirements.txt`: Project dependencies.

## Setup Instructions
1. Install dependencies: `pip install -r requirements.txt`
2. Run data pipeline:
   - `python src/data_generator.py`
   - `python src/features.py`
   - `python src/dim_reduction.py`
3. Train model: `python src/model_trainer.py`
4. Launch Dashboard: `streamlit run app.py`

## Portfolio Highlights
Designed to showcase:
- Clean code architecture.
- Advanced ML orchestration with LangGraph.
- Modern MLOps practices with MLflow.
- Impactful data visualization for business stakeholders.
