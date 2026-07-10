import os
import requests

def download_dataset():
    url = "https://raw.githubusercontent.com/satishgunjal/House-Price-Prediction-Project/master/Bengaluru_House_Data.csv"
    data_dir = os.path.join(os.getcwd(), "data")
    os.makedirs(data_dir, exist_ok=True)
    
    file_path = os.path.join(data_dir, "Bengaluru_House_Data.csv")
    
    print(f"Downloading dataset from {url}...")
    try:
        response = requests.get(url)
        response.raise_for_status()
        
        with open(file_path, "wb") as f:
            f.write(response.content)
            
        print(f"Dataset successfully downloaded and saved to: {file_path}")
        print(f"File size: {os.path.getsize(file_path) / (1024 * 1024):.2f} MB")
    except Exception as e:
        print(f"An error occurred while downloading: {e}")
        raise

if __name__ == "__main__":
    download_dataset()
