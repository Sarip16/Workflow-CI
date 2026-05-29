import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import os
import shutil

def train_model():
    print("Memuat dataset untuk CI Pipeline...")
    df = pd.read_csv('credit_risk_clean.csv')
    X = df.drop('loan_status', axis=1)
    y = df['loan_status']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Melatih model Random Forest...")
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    
    # Menyimpan model secara lokal untuk dibungkus oleh Docker
    model_dir = "saved_model"
    if os.path.exists(model_dir):
        shutil.rmtree(model_dir)
        
    mlflow.sklearn.save_model(model, model_dir)
    print(f"Selesai! Model berhasil disimpan di folder '{model_dir}'.")

if __name__ == "__main__":
    train_model()