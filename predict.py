import os
import argparse
import joblib
import pandas as pd

def parse_args():
    parser = argparse.ArgumentParser(description="Predict Bangalore House Prices using trained Linear Regression Model.")
    
    # Required arguments
    parser.add_argument("--location", type=str, required=True,
                        help="Location of the house (e.g., 'Whitefield', 'Electronic City Phase II')")
    parser.add_argument("--sqft", type=float, required=True,
                        help="Total area in square feet (e.g., 1200, 1500)")
    parser.add_argument("--bath", type=int, required=True,
                        help="Number of bathrooms (e.g., 2, 3)")
    parser.add_argument("--bhk", type=int, required=True,
                        help="Number of bedrooms/BHK (e.g., 2, 3)")
    
    # Optional arguments with reasonable defaults
    parser.add_argument("--area_type", type=str, default="Super built-up Area",
                        choices=["Super built-up Area", "Plot Area", "Built-up Area", "Carpet Area"],
                        help="Area type (default: 'Super built-up Area')")
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 1. Load model and metadata
    model_path = os.path.join("models", "house_price_model.pkl")
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}. Please run train.py first.")
        return
        
    model_data = joblib.load(model_path)
    pipeline = model_data['pipeline']
    valid_locations = model_data['valid_locations']
    
    # 2. Preprocess input parameters
    location_input = args.location.strip()
    
    # Check if location is known, else map to 'Other'
    if location_input not in valid_locations:
        print(f"Note: Location '{location_input}' was not in primary training dataset. Mapping to 'Other'.")
        location_input = 'Other'
        
    # 3. Create input dataframe
    input_data = pd.DataFrame([{
        'location': location_input,
        'total_sqft': args.sqft,
        'bath': args.bath,
        'bhk': args.bhk,
        'area_type': args.area_type
    }])
    
    # 4. Predict
    prediction = pipeline.predict(input_data)[0]
    
    # Format and display output
    print("\n==============================================")
    print("        HOUSE PRICE PREDICTION RESULTS        ")
    print("==============================================")
    print(f" Input Location : {args.location}")
    print(f" Mapped Location: {location_input}")
    print(f" Total Area     : {args.sqft:.1f} sqft")
    print(f" Bedrooms (BHK) : {args.bhk}")
    print(f" Bathrooms      : {args.bath}")
    print(f" Area Type      : {args.area_type}")
    print("----------------------------------------------")
    print(f" Estimated Price: {prediction:.2f} Lakhs (Approx. Rs. {prediction * 100000:,.2f})")
    print("==============================================\n")

if __name__ == "__main__":
    main()
