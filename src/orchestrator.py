import os
from typing import TypedDict, List, Dict
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage, HumanMessage
import pandas as pd
import numpy as np

# Define State
class AnalysisState(TypedDict):
    transaction_id: str
    features: Dict
    ml_prediction: int
    ml_probability: float
    genai_reasoning: str
    risk_level: str
    report: str

# Define Nodes
def ml_classification_node(state: AnalysisState):
    """Simulates the ML model inference."""
    # In a real app, load the saved MLflow model
    # Here we simulate based on data flags
    prob = 0.85 if state['features'].get('note_risk_flag') == 1 else 0.05
    prediction = 1 if prob > 0.5 else 0
    
    return {
        "ml_prediction": prediction,
        "ml_probability": prob
    }

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate

def genai_reasoning_node(state: AnalysisState):
    """
    Uses real GenAI Few-Shot reasoning if API key is available.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    notes = state['features'].get('transaction_notes', '')
    amount = state['features'].get('amount', 0)
    
    if not api_key:
        # Fallback simulated reasoning
        reasoning = "Normal transaction pattern."
        if state['ml_prediction'] == 1:
            reasoning = f"FLAGGED: High-risk keywords found in notes. Pattern matches common fraud templates (Simulated Few-shot)."
        return {"genai_reasoning": reasoning}

    # Few-shot examples
    examples = [
        {"input": "TX at luxury store, amount $5000, high velocity", "output": "Critical: High velocity on large amount is a hallmark of stolen credentials."},
        {"input": "Small $1 tx, unknown merchant, card testing", "output": "Warning: Typical card testing behavior for verifying validity."},
    ]
    
    example_prompt = ChatPromptTemplate.from_messages([("human", "{input}"), ("ai", "{output}")])
    few_shot_prompt = FewShotChatMessagePromptTemplate(
        example_prompt=example_prompt,
        examples=examples,
    )

    final_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a fraud analyst expert. Analyze the following transaction based on these examples."),
        few_shot_prompt,
        ("human", "Analyze: {notes}, Amount: ${amount}, ML Flag: {ml_flag}")
    ])
    
    llm = ChatOpenAI(model="gpt-3.5-turbo")
    chain = final_prompt | llm
    
    try:
        res = chain.invoke({
            "notes": notes,
            "amount": amount,
            "ml_flag": state['ml_prediction']
        })
        return {"genai_reasoning": res.content}
    except Exception as e:
        return {"genai_reasoning": f"Reasoning engine error: {str(e)}"}

def risk_consolidation_node(state: AnalysisState):
    """Consolidates results into a final risk level and report."""
    risk = "Low"
    if state['ml_probability'] > 0.8:
        risk = "Critical"
    elif state['ml_probability'] > 0.4:
        risk = "Medium"
        
    report = f"Fraud Analysis Report for TX: {state['transaction_id']}\n"
    report += f"Risk Level: {risk}\n"
    report += f"ML Prob: {state['ml_probability']:.2f}\n"
    report += f"Analysis: {state['genai_reasoning']}"
    
    return {"risk_level": risk, "report": report}

# Build Graph
builder = StateGraph(AnalysisState)

builder.add_node("ml_classifier", ml_classification_node)
builder.add_node("genai_reasoner", genai_reasoning_node)
builder.add_node("risk_consolidator", risk_consolidation_node)

builder.set_entry_point("ml_classifier")
builder.add_edge("ml_classifier", "genai_reasoner")
builder.add_edge("genai_reasoner", "risk_consolidator")
builder.add_edge("risk_consolidator", END)

orchestrator = builder.compile()

def run_analysis(transaction_id, features_dict):
    """Main entry point to run the graph."""
    initial_state = {
        "transaction_id": transaction_id,
        "features": features_dict,
        "ml_prediction": 0,
        "ml_probability": 0.0,
        "genai_reasoning": "",
        "risk_level": "",
        "report": ""
    }
    return orchestrator.invoke(initial_state)

if __name__ == "__main__":
    # Test run
    sample_features = {
        "transaction_notes": "Unusual high velocity txn",
        "amount": 1200,
        "note_risk_flag": 1
    }
    result = run_analysis("TX12345", sample_features)
    print(result['report'])
