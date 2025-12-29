import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
try:
    import umap
except ImportError:
    print("UMAP not installed. Falling back to PCA only.")
    umap = None
import os

def analyze_and_reduce(df):
    """
    Analyzes feature space and applies dimensionality reduction if necessary.
    Condition: Multi-collinearity or high dimensionality (>10 features).
    """
    # 1. Prepare data (Drop non-numeric and target)
    features_to_drop = ['transaction_id', 'customer_id', 'timestamp', 'merchant', 'category', 'transaction_notes', 'is_fraud']
    X = df.drop(columns=features_to_drop)
    y = df['is_fraud']
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 2. Multi-collinearity analysis (Correlation Matrix)
    corr = X.corr()
    high_corr = (corr.abs() > 0.8).sum().sum() - len(corr) # Subtract diagonal
    
    print(f"Feature space size: {X.shape[1]}")
    print(f"High correlation pairs (>0.8): {high_corr // 2}")
    
    # Decision Logic: Apply Reduction if beneficial
    should_reduce = X.shape[1] > 5 or high_corr > 0
    
    if should_reduce:
        print("Dimensionality reduction is deemed BENEFICIAL. Applying PCA/UMAP...")
        
        # PCA for 2D visualization
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        # Save visualizations
        plt.figure(figsize=(10, 6))
        sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=y, palette='viridis', alpha=0.6)
        plt.title('2D PCA Cluster Analysis: Fraud vs Non-Fraud')
        plt.xlabel('PC1')
        plt.ylabel('PC2')
        plt.grid(True)
        
        if not os.path.exists('plots'):
            os.makedirs('plots')
        plt.savefig('plots/pca_clusters.png')
        print("PCA plot saved to plots/pca_clusters.png")
        
        # Heatmap for analyst
        plt.figure(figsize=(12, 10))
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
        plt.title('Feature Correlation Heatmap')
        plt.savefig('plots/correlation_heatmap.png')
        print("Correlation heatmap saved to plots/correlation_heatmap.png")
        
        return X_pca
    else:
        print("Dimensionality reduction skipped (not necessary for current feature size/redundancy).")
        return None

if __name__ == "__main__":
    try:
        df = pd.read_csv('data/features.csv')
        reduced_features = analyze_and_reduce(df)
        if reduced_features is not None:
            # We would typically save these for downstream models
            pd.DataFrame(reduced_features, columns=['PC1', 'PC2']).to_csv('data/reduced_features.csv', index=False)
            print("Reduced features saved to data/reduced_features.csv")
    except FileNotFoundError:
        print("Error: data/features.csv not found. Run src/features.py first.")
