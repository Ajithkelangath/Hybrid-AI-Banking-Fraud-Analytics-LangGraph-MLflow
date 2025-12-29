import pandas as pd
import numpy as np
from datetime import datetime

def engineer_features(df):
    """
    Implements feature engineering for:
    - Time-based features
    - Frequency features
    - Customer behavior stats
    - Categorical encoding
    """
    print("Engineering features...")
    
    # Ensure timestamp is datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # 1. Time-based features
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    df['is_night'] = ((df['hour'] >= 22) | (df['hour'] <= 6)).astype(int)
    
    # 2. Behavioral features (Frequency & Stats)
    # Average transaction amount for this customer
    cust_stats = df.groupby('customer_id')['amount'].agg(['mean', 'std']).reset_index()
    cust_stats.columns = ['customer_id', 'avg_amount', 'std_amount']
    df = df.merge(cust_stats, on='customer_id', how='left')
    
    # Transaction frequency (count in last 24h) - simplified for demo
    df = df.sort_values(['customer_id', 'timestamp'])
    df = df.set_index('timestamp')
    df['tx_count_24h'] = df.groupby('customer_id')['amount'].rolling('1D').count().reset_index(level=0, drop=True)
    df = df.reset_index()
    
    # Relative amount (amount / avg_amount)
    df['amount_ratio'] = df['amount'] / (df['avg_amount'] + 1e-9)
    
    # 3. Categorical Encoding (Target Encoding simulation for categories)
    # In a real pipeline, we'd use Scikit-learn or CategoryEncoders
    category_fraud_rate = df.groupby('category')['is_fraud'].mean().to_dict()
    df['category_risk_score'] = df['category'].map(category_fraud_rate)
    
    # 4. Text features from GenAI notes (simplified)
    # Look for keywords in transaction_notes
    high_risk_keywords = ['unusual', 'high velocity', 'mismatch', 'high-risk', 'warning']
    df['note_risk_flag'] = df['transaction_notes'].str.lower().apply(
        lambda x: 1 if any(word in x for word in high_risk_keywords) else 0
    )
    
    return df

if __name__ == "__main__":
    try:
        df = pd.read_csv('data/transactions.csv')
        df_feats = engineer_features(df)
        df_feats.to_csv('data/features.csv', index=False)
        print("Feature engineering complete. Saved to data/features.csv")
        print(f"Engineered {len(df_feats.columns)} features.")
    except FileNotFoundError:
        print("Error: data/transactions.csv not found. Run src/data_generator.py first.")
