# train_models.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import joblib

# Load data
data = pd.read_csv(r'C:\Users\yash2\OneDrive\Desktop\HeartPredictionSystem\data\heart.csv')

print(data.columns)

# Features and target
X = data.drop('condition', axis=1)
y = data['condition']

# Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train models
log_model = LogisticRegression()
rf_model = RandomForestClassifier()
svm_model = SVC(probability=True)

log_model.fit(X_train, y_train)
rf_model.fit(X_train, y_train)
svm_model.fit(X_train, y_train)

# Save models and scaler
joblib.dump(log_model, 'models/logistic_model.pkl')
joblib.dump(rf_model, 'models/random_forest_model.pkl')
joblib.dump(svm_model, 'models/svm_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')

print("✅ All models and scaler saved in the 'models' folder.")
