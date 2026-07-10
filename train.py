import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn import metrics
import joblib

from preprocess import preprocess_raw_data

def train_model():
    # 1. Load data
    data_path = os.path.join("data", "Bengaluru_House_Data.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please run download_data.py first.")
        
    print("Loading dataset...")
    df = pd.read_csv(data_path)
    
    # 2. Preprocess data
    print("Preprocessing data and removing outliers...")
    df_clean = preprocess_raw_data(df)
    print(f"Original dataset size: {len(df)}")
    print(f"Cleaned dataset size: {len(df_clean)}")
    
    # 3. Handle rare locations to reduce one-hot encoding dimensions
    print("Simplifying location feature...")
    location_stats = df_clean['location'].value_counts()
    # Locations with less than 10 entries are mapped to 'Other'
    locations_less_than_10 = location_stats[location_stats < 10]
    df_clean['location'] = df_clean['location'].apply(lambda x: 'Other' if x in locations_less_than_10 else x)
    
    # Save the list of valid locations (excluding 'Other' if we want, or keeping it)
    valid_locations = sorted(list(df_clean['location'].unique()))
    print(f"Number of unique locations after grouping: {len(valid_locations)}")
    
    # 4. Separate features and target
    X = df_clean[['location', 'total_sqft', 'bath', 'bhk', 'area_type']]
    y = df_clean['price']
    
    # 5. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training set size: {len(X_train)}")
    print(f"Testing set size: {len(X_test)}")
    
    # 6. Build the pipeline
    numeric_features = ['total_sqft', 'bath', 'bhk']
    categorical_features = ['location', 'area_type']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
        ]
    )
    
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', LinearRegression())
    ])
    
    # 7. Train the model
    print("Training linear regression model...")
    pipeline.fit(X_train, y_train)
    
    # 8. Evaluate the model
    print("Evaluating model...")
    y_pred_train = pipeline.predict(X_train)
    y_pred_test = pipeline.predict(X_test)
    
    r2_train = metrics.r2_score(y_train, y_pred_train)
    r2_test = metrics.r2_score(y_test, y_pred_test)
    mae = metrics.mean_absolute_error(y_test, y_pred_test)
    mse = metrics.mean_squared_error(y_test, y_pred_test)
    rmse = np.sqrt(mse)
    
    print("\n--- Model Performance Metrics ---")
    print(f"Train R^2 Score: {r2_train:.4f}")
    print(f"Test R^2 Score:  {r2_test:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:.2f} Lakhs")
    print(f"Mean Squared Error (MSE):  {mse:.2f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f} Lakhs")
    
    # 9. Save model and metadata
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "house_price_model.pkl")
    
    model_data = {
        'pipeline': pipeline,
        'valid_locations': valid_locations,
        'metrics': {
            'r2_train': r2_train,
            'r2_test': r2_test,
            'mae': mae,
            'rmse': rmse
        }
    }
    
    print(f"Saving trained model and metadata to {model_path}...")
    joblib.dump(model_data, model_path)
    print("Model training pipeline completed successfully!")

if __name__ == "__main__":
    train_model()
