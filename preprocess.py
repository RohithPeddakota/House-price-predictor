import pandas as pd
import numpy as np

def clean_total_sqft(x):
    """
    Cleans the total_sqft column.
    Handles numbers, ranges (e.g. 2100 - 2850), and various area units (Sq. Meter, Sq. Yards, Acres, etc.)
    Converts all valid formats to Sq. Feet. Returns None for invalid or unparseable formats.
    """
    if pd.isna(x):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    
    x = str(x).strip()
    if '-' in x:
        tokens = x.split('-')
        if len(tokens) == 2:
            try:
                return (float(tokens[0].strip()) + float(tokens[1].strip())) / 2
            except ValueError:
                return None
    try:
        return float(x)
    except ValueError:
        # Check for common units and convert to Square Feet
        x_lower = x.lower()
        try:
            if 'sq. meter' in x_lower or 'sq.meter' in x_lower:
                val = float(x_lower.replace('sq. meter', '').replace('sq.meter', '').strip())
                return val * 10.7639
            elif 'sq. yards' in x_lower or 'sq.yards' in x_lower or 'sq. yard' in x_lower or 'sq.yard' in x_lower:
                val = float(x_lower.replace('sq. yards', '').replace('sq.yards', '').replace('sq. yard', '').replace('sq.yard', '').strip())
                return val * 9.0
            elif 'acre' in x_lower:
                val = float(x_lower.replace('acres', '').replace('acre', '').strip())
                return val * 43560.0
            elif 'guntha' in x_lower:
                val = float(x_lower.replace('guntha', '').strip())
                return val * 1089.0
            elif 'sq. yards' in x_lower:
                val = float(x_lower.replace('sq. yards', '').strip())
                return val * 9.0
        except ValueError:
            pass
        return None

def clean_size(x):
    """
    Extracts the BHK / bedroom count as an integer from text (e.g., '2 BHK' -> 2).
    """
    if pd.isna(x):
        return None
    if isinstance(x, (int, float)):
        return int(x)
    
    x = str(x).strip()
    tokens = x.split(' ')
    try:
        return int(tokens[0])
    except ValueError:
        return None

def preprocess_raw_data(df):
    """
    Main preprocessing routine for training.
    Cleans columns, drops NaNs/unneeded variables, removes statistical outliers,
    and returns a clean, regression-ready dataframe.
    """
    df = df.copy()
    
    # 1. Drop highly sparse or unneeded columns
    df = df.drop(columns=['society', 'availability'], errors='ignore')
    
    # 2. Clean 'total_sqft' and 'size' (BHK)
    df['total_sqft'] = df['total_sqft'].apply(clean_total_sqft)
    df['bhk'] = df['size'].apply(clean_size)
    df = df.drop(columns=['size'], errors='ignore')
    
    # 3. Drop rows with null values in essential columns
    df = df.dropna(subset=['price', 'total_sqft', 'bhk', 'location'])
    
    # 4. Fill missing values for minor columns
    df['bath'] = df['bath'].fillna(df['bath'].median())
    df['balcony'] = df['balcony'].fillna(0)
    
    # 5. Clean text categories
    df['location'] = df['location'].apply(lambda x: str(x).strip())
    df['area_type'] = df['area_type'].apply(lambda x: str(x).strip())
    
    # 6. Outlier Removal
    # 6.1 Size per bedroom outlier: usually >= 300 sqft per bedroom
    df = df[~(df['total_sqft'] / df['bhk'] < 300)]
    
    # 6.2 Price per sqft outliers (by location, group locations with at least 5 properties)
    df['price_per_sqft'] = (df['price'] * 100000) / df['total_sqft']
    
    def remove_pps_outliers(data):
        df_out = pd.DataFrame()
        for key, subdf in data.groupby('location'):
            if len(subdf) >= 5:
                m = np.mean(subdf.price_per_sqft)
                st = np.std(subdf.price_per_sqft)
                reduced_df = subdf[(subdf.price_per_sqft > (m - st)) & (subdf.price_per_sqft <= (m + st))]
                df_out = pd.concat([df_out, reduced_df], ignore_index=True)
            else:
                # Keep small locations for now (they will be grouped into 'Other' later)
                df_out = pd.concat([df_out, subdf], ignore_index=True)
        return df_out
        
    df = remove_pps_outliers(df)
    
    # 6.3 Bathroom outlier: bath should not be more than BHK + 1
    df = df[df['bath'] <= df['bhk'] + 1]
    
    # Clean up price_per_sqft
    df = df.drop(columns=['price_per_sqft'])
    
    return df
