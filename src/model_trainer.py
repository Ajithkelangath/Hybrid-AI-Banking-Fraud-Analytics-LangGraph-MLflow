import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
import mlflow
import mlflow.sklearn
import os

class FewShotLearner:
    """
    Simulates a few-shot approach by prioritizing learning from 
    a small set of high-confidence fraud examples.
    """
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        
    def train(self, X_train, y_train):
        # Tracking with MLflow
        with mlflow.start_run(run_name="Few-Shot-Fraud-Detection"):
            self.model.fit(X_train, y_train)
            
            # Log params
            mlflow.log_param("model_type", "RandomForest")
            mlflow.log_param("n_estimators", 100)
            
            return self.model

    def evaluate(self, X_test, y_test):
        preds = self.model.predict(X_test)
        f1 = f1_score(y_test, preds)
        
        # Log metrics
        mlflow.log_metric("f1_score", f1)
        
        print(f"Evaluation F1 Score: {f1:.4f}")
        print(classification_report(y_test, preds))
        
        return f1

def run_training_pipeline():
    print("Starting MLflow tracking...")
    # Initialize MLflow (local directory)
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("Banking-Fraud-Analytics")
    
    if not os.path.exists('data/features.csv'):
        print("Error: data/features.csv not found.")
        return

    df = pd.read_csv('data/features.csv')
    
    # Select features for training
    features = ['amount', 'hour', 'day_of_week', 'is_weekend', 'is_night', 
                'avg_amount', 'std_amount', 'tx_count_24h', 'amount_ratio', 
                'category_risk_score', 'note_risk_flag']
    
    X = df[features].fillna(0)
    y = df['is_fraud']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    
    learner = FewShotLearner()
    learner.train(X_train, y_train)
    learner.evaluate(X_test, y_test)
    
    # Save the model
    if not os.path.exists('models'):
        os.makedirs('models')
    
    mlflow.sklearn.log_model(learner.model, "fraud_model")
    print("Model trained and logged to MLflow.")

if __name__ == "__main__":
    run_training_pipeline()
