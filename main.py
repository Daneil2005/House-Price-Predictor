import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# 1. Load Data
# We use Pandas to read the CSV file neatly
print("Loading dataset...")
try:
    df = pd.read_csv('dataset.csv')
    print("Data loaded successfully!")
    print(df.head()) # Show first few rows
except FileNotFoundError:
    print("Error: dataset.csv not found!")
    exit()

# 2. Prepare Data
# Features (Input): Area, Distance
X = df[['Area', 'Distance_to_Center']]
# Target (Output): Price
y = df['Price']

# 3. Train Model
print("\nTraining the model...")
model = LinearRegression()
model.fit(X, y)
print("Model trained! 🚀")

# 4. Interactive Prediction
print("\n--- House Price Predictor ---")
try:
    user_area = float(input("Enter Area (sq meters): "))
    user_dist = float(input("Enter Distance to Center (km): "))

    # Predict
    user_data = [[user_area, user_dist]]
    # We use a DataFrame for prediction to match input names (removes warning)
    user_df = pd.DataFrame(user_data, columns=['Area', 'Distance_to_Center'])
    
    price = model.predict(user_df)
    
    print(f"\n💰 Estimated Price: ${int(price[0])}")
    print("-" * 30)

    # Insight (Coefficients)
    print("Model Logic:")
    print(f"Effect of 1m² Area: +${int(model.coef_[0])}")
    print(f"Effect of 1km Distance: ${int(model.coef_[1])} (Negative means cheaper)")

except ValueError:
    print("Please enter valid numbers!")
