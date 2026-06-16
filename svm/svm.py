# svm.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("ecommerce_sales_data.csv")

# Preview data
print(df.head())

# Drop missing values
df = df.dropna()

# Convert 'Order Date' to numeric (important!)
df['Order Date'] = pd.to_datetime(df['Order Date'])
df['Order Date'] = df['Order Date'].map(pd.Timestamp.toordinal)

# Encode categorical columns
for col in df.select_dtypes(include=['object', 'string']).columns:
    df[col] = LabelEncoder().fit_transform(df[col])

# Define target (choose one)
target_column = "Sales"   # You can also try "Profit"

X = df.drop(target_column, axis=1)
y = df[target_column]

# Feature scaling (important for SVM)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Train SVR model
model = SVR(kernel='rbf')
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation (REGRESSION metrics)
print("\nMean Squared Error (MSE):", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))