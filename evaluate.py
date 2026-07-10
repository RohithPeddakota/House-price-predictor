import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from preprocess import preprocess_raw_data

def evaluate_and_plot():
    # 1. Load model data
    model_path = os.path.join("models", "house_price_model.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained model not found at {model_path}. Please run train.py first.")
        
    print("Loading model and metadata...")
    model_data = joblib.load(model_path)
    pipeline = model_data['pipeline']
    valid_locations = model_data['valid_locations']
    
    # 2. Load dataset to get test split
    data_path = os.path.join("data", "Bengaluru_House_Data.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}.")
        
    df = pd.read_csv(data_path)
    df_clean = preprocess_raw_data(df)
    
    # Group rare locations same as training
    df_clean['location'] = df_clean['location'].apply(lambda x: x if x in valid_locations else 'Other')
    
    X = df_clean[['location', 'total_sqft', 'bath', 'bhk', 'area_type']]
    y = df_clean['price']
    
    # Train-test split (same random state to get exact test set)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 3. Generate predictions
    print("Predicting prices for the test set...")
    y_pred = pipeline.predict(X_test)
    residuals = y_test - y_pred
    
    # 4. Create plots
    print("Generating evaluation plots...")
    os.makedirs("plots", exist_ok=True)
    
    # Set standard aesthetics
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    # Plot 1: Actual vs Predicted
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.5, ax=axes[0], color="#2b5c8f")
    # Draw identity line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    axes[0].plot([min_val, max_val], [min_val, max_val], '--r', lw=2)
    axes[0].set_title("Actual vs. Predicted House Prices", fontsize=14, fontweight='bold')
    axes[0].set_xlabel("Actual Price (Lakhs)", fontsize=12)
    axes[0].set_ylabel("Predicted Price (Lakhs)", fontsize=12)
    
    # Plot 2: Residuals Plot
    sns.scatterplot(x=y_pred, y=residuals, alpha=0.5, ax=axes[1], color="#e07a5f")
    axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[1].set_title("Residuals vs. Predicted Prices", fontsize=14, fontweight='bold')
    axes[1].set_xlabel("Predicted Price (Lakhs)", fontsize=12)
    axes[1].set_ylabel("Residuals (Actual - Predicted)", fontsize=12)
    
    # Plot 3: Residual Distribution
    sns.histplot(residuals, kde=True, ax=axes[2], color="#81b29a", bins=30)
    axes[2].set_title("Distribution of Residuals", fontsize=14, fontweight='bold')
    axes[2].set_xlabel("Residual Value (Lakhs)", fontsize=12)
    axes[2].set_ylabel("Density", fontsize=12)
    
    plt.tight_layout()
    plot_path = os.path.join("plots", "evaluation_plots.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    print(f"Evaluation plots saved successfully to: {plot_path}")

if __name__ == "__main__":
    evaluate_and_plot()
