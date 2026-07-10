# Bangalore House Price Prediction (Linear Regression)

This repository contains a full end-to-end Machine Learning pipeline to predict house prices in Bangalore using a Linear Regression model. It is based on the popular Bangalore House Prices dataset from Kaggle, featuring complex cleaning of mixed-unit size dimensions, outlier removal, location grouping, and scikit-learn preprocessing pipelines.

## Project Structure

*   `data/` - Holds the raw housing dataset (`Bengaluru_House_Data.csv`).
*   `models/` - Stores the trained scikit-learn pipeline/model (`house_price_model.pkl`).
*   `plots/` - Saves model evaluation plots (`evaluation_plots.png`).
*   `requirements.txt` - Python dependencies.
*   `download_data.py` - Script to fetch the dataset from the repository mirror.
*   `preprocess.py` - Core preprocessing module containing text cleaning, unit conversion, and outlier removal logic.
*   `train.py` - Loads data, cleans it, splits train/test, builds the Pipeline, fits the model, and saves the output.
*   `evaluate.py` - Generates actual-vs-predicted, residual plots, and residual distribution.
*   `predict.py` - Command-line interface for running predictions on new properties.

## Setup and Installation

1. Install the required Python packages:
   ```bash
   pip install -r requirements.txt
   ```

2. Download the dataset:
   ```bash
   python download_data.py
   ```

## Model Training & Evaluation

1. Train the Linear Regression model:
   ```bash
   python train.py
   ```
   This will clean the raw dataset (grouping sparse locations, parsing sizes, and converting sqft values), train the model, print metrics, and save the model to `models/house_price_model.pkl`.

2. Generate model performance plots:
   ```bash
   python evaluate.py
   ```
   This generates evaluation graphs at `plots/evaluation_plots.png` showing:
   *   **Actual vs. Predicted House Prices**
   *   **Residuals vs. Predicted Prices**
   *   **Distribution of Residuals**

## Running Predictions (CLI)

Use the CLI script to estimate house prices by passing parameters:

```bash
python predict.py --location "Whitefield" --sqft 1500 --bath 3 --bhk 3 --area_type "Super built-up Area"
```

### Parameters:
*   `--location`: The location in Bangalore (e.g. `'Whitefield'`, `'Sarjapur Road'`, `'Electronic City'`). If the location has very few samples or is unknown, it will automatically fall back to `'Other'`.
*   `--sqft`: Total size of the house in square feet.
*   `--bath`: Number of bathrooms.
*   `--bhk`: Number of bedrooms.
*   `--area_type`: Optional. One of: `'Super built-up Area'`, `'Plot Area'`, `'Built-up Area'`, `'Carpet Area'` (default: `'Super built-up Area'`).

### Example Output:
```text
==============================================
        HOUSE PRICE PREDICTION RESULTS        
==============================================
 Input Location : Whitefield
 Mapped Location: Whitefield
 Total Area     : 1500.0 sqft
 Bedrooms (BHK) : 3
 Bathrooms      : 3
 Area Type      : Super built-up Area
----------------------------------------------
 Estimated Price: 126.06 Lakhs (Approx. Rs. 12,605,644.08)
==============================================
```
<img width="6000" height="1800" alt="evaluation_plots" src="https://github.com/user-attachments/assets/18800546-2ec6-4603-a15e-8f776582deab" />
