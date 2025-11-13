import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import joblib

# Load dataset
data = pd.read_csv('house.csv')  # Ensure this matches your actual file name
print("Columns in dataset:", data.columns.tolist())

# 🧹 Handle missing values
# Option 1: Drop rows with missing values
data = data.dropna(subset=['area', 'bedrooms', 'price'])

# Option 2 (alternative): Fill missing values
# data['area'].fillna(data['area'].mean(), inplace=True)
# data['bedrooms'].fillna(data['bedrooms'].median(), inplace=True)
# data['price'].fillna(data['price'].mean(), inplace=True)

# Use correct column names (from your dataset)
X = data[['area', 'bedrooms']]  # Independent variables
y = data['price']               # Dependent variable

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Evaluate model performance
r2 = r2_score(y_test, y_pred)
print(f"Model R² Score: {r2:.2f}")

# Save model and R² score
joblib.dump({'model': model, 'r2_score': r2}, 'linear_model.pkl')
print("✅ Model and R² score saved successfully in 'linear_model.pkl'")
