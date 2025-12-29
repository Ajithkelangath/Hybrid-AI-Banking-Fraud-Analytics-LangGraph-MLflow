import pandas as pd
import numpy as np
from faker import Faker
import random
from datetime import datetime, timedelta
import os
from dotenv import load_dotenv

load_dotenv()

fake = Faker()

def generate_base_transactions(n=1000):
    """Generates basic transaction structure using Faker."""
    data = []
    customer_ids = [f"C{str(i).zfill(5)}" for i in range(1, 101)]
    
    start_date = datetime(2023, 1, 1)
    
    for _ in range(n):
        customer_id = random.choice(customer_ids)
        timestamp = start_date + timedelta(
            days=random.randint(0, 365),
            hours=random.randint(0, 23),
            minutes=random.randint(0, 59)
        )
        
        amount = round(random.uniform(5, 5000), 2)
        merchant = fake.company()
        category = random.choice(['Groceries', 'Electronics', 'Travel', 'Dining', 'Services', 'Retail'])
        
        # Initial label (will be refined with patterns)
        is_fraud = 0
        
        data.append({
            'transaction_id': fake.uuid4(),
            'customer_id': customer_id,
            'timestamp': timestamp,
            'amount': amount,
            'merchant': merchant,
            'category': category,
            'is_fraud': is_fraud
        })
    
    return pd.DataFrame(data)

def inject_fraud_patterns(df):
    """Injects realistic fraud patterns into the dataset."""
    
    # 1. High-frequency small transactions (Card Testing)
    for _ in range(5):
        cust = random.choice(df['customer_id'].unique())
        base_time = df[df['customer_id'] == cust]['timestamp'].iloc[0]
        for i in range(5):
            new_row = {
                'transaction_id': fake.uuid4(),
                'customer_id': cust,
                'timestamp': base_time + timedelta(minutes=i*2),
                'amount': round(random.uniform(1, 10), 2),
                'merchant': "Unknown Online Store",
                'category': 'Services',
                'is_fraud': 1
            }
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

    # 2. Large transactions after dormancy
    for _ in range(5):
        cust = random.choice(df['customer_id'].unique())
        new_row = {
            'transaction_id': fake.uuid4(),
            'customer_id': cust,
            'timestamp': datetime(2023, 12, 31),
            'amount': round(random.uniform(8000, 15000), 2),
            'merchant': "Luxury Goods Corp",
            'category': 'Retail',
            'is_fraud': 1
        }
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

    return df

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

def add_genai_descriptions(df):
    """
    Uses LLM to generate realistic transaction narratives.
    Falls back to template-based generation if no API key is found.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    
    if not api_key:
        print("OPENAI_API_KEY not found. Using template-based Fallback for descriptions.")
        normal_notes = ["Routine purchase at {merchant}", "Weekly {category} shopping", "Payment for services rendered"]
        fraud_notes = ["Unusual location detected", "High velocity txn", "Large amount mismatch"]
        
        df['transaction_notes'] = df.apply(
            lambda x: random.choice(fraud_notes) if x['is_fraud'] == 1 else random.choice(normal_notes).format(merchant=x['merchant'], category=x['category']),
            axis=1
        )
        return df

    print("Generating LLM narratives for transactions...")
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
    prompt = ChatPromptTemplate.from_template(
        "Generate a short, realistic banking transaction description for a {type} transaction. "
        "Merchant: {merchant}, Category: {category}, Amount: ${amount}. "
        "Keep it under 15 words."
    )
    chain = prompt | llm

    descriptions = []
    # To save tokens/time in demo, we generate for a subset or just batch
    for _, row in df.iterrows():
        txn_type = "suspicious/fraudulent" if row['is_fraud'] == 1 else "normal"
        try:
            res = chain.invoke({
                "type": txn_type,
                "merchant": row['merchant'],
                "category": row['category'],
                "amount": row['amount']
            })
            descriptions.append(res.content)
        except Exception:
            descriptions.append("Transaction processed at " + row['merchant'])
            
    df['transaction_notes'] = descriptions
    return df

if __name__ == "__main__":
    print("Generating synthetic banking data (Scaled for Portfolio)...")
    # Generating 20,000 base transactions
    df = generate_base_transactions(20000)
    
    # Inject more variety and volume of fraud
    print("Injecting adversarial fraud patterns...")
    # 1. Card Testing (High Velocity) - 50 iterations
    for _ in range(50):
        cust = random.choice(df['customer_id'].unique())
        base_time = df[df['customer_id'] == cust]['timestamp'].iloc[0]
        for i in range(5):
            new_row = {
                'transaction_id': fake.uuid4(),
                'customer_id': cust,
                'timestamp': base_time + timedelta(minutes=i*2),
                'amount': round(random.uniform(1, 15), 2),
                'merchant': "Unknown Digital Store",
                'category': 'Services',
                'is_fraud': 1
            }
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

    # 2. Stealthy Fraud (Matches normal amounts/categories)
    for _ in range(100):
        cust = random.choice(df['customer_id'].unique())
        new_row = {
            'transaction_id': fake.uuid4(),
            'customer_id': cust,
            'timestamp': df[df['customer_id'] == cust]['timestamp'].sample(1).iloc[0] + timedelta(hours=1),
            'amount': round(random.uniform(20, 100), 2),
            'merchant': "Grocery Mart",
            'category': 'Groceries',
            'is_fraud': 1
        }
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

    # 3. Legitimate High Spenders (Adversarial: Normal but looks like fraud)
    print("Adding legitimate high-value 'borderline' cases...")
    for _ in range(50):
        cust = random.choice(df['customer_id'].unique())
        new_row = {
            'transaction_id': fake.uuid4(),
            'customer_id': cust,
            'timestamp': datetime(2023, 12, 15),
            'amount': round(random.uniform(7000, 12000), 2),
            'merchant': "Holiday Travel Agency",
            'category': 'Travel',
            'is_fraud': 0 # NOT FRAUD
        }
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

    df = add_genai_descriptions(df)
    
    # Sort by timestamp
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    output_path = 'data/transactions.csv'
    df.to_csv(output_path, index=False)
    print(f"Data saved to {output_path}. Total transactions: {len(df)}")
    print(f"Fraud distribution:\n{df['is_fraud'].value_counts()}")
