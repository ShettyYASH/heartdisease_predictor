from flask import Flask, render_template, request
import joblib
import numpy as np
import os
from datetime import datetime

# ✅ FIRST: create Flask app
app = Flask(__name__)

# ✅ THEN: load models
logistic_model = joblib.load("models/logistic_regression.pkl")
rf_model = joblib.load("models/random_forest_model.pkl")
svm_model = joblib.load("models/svm_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# ---------------- HOME ----------------
@app.route("/")
def home():
    return render_template("index.html")

# ---------------- PREDICT ----------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        features = [
            float(request.form["age"]),
            float(request.form["sex"]),
            float(request.form["cp"]),
            float(request.form["trestbps"]),
            float(request.form["chol"]),
            float(request.form["fbs"]),
            float(request.form["restecg"]),
            float(request.form["thalach"]),
            float(request.form["exang"]),
            float(request.form["oldpeak"]),
            float(request.form["slope"]),
            float(request.form["ca"]),
            float(request.form["thal"])
        ]

        final_features = scaler.transform([features])
        prediction = rf_model.predict(final_features)[0]

        # -------- SAVE REPORT --------
        os.makedirs("static/reports", exist_ok=True)

        filename = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        filepath = os.path.join("static/reports", filename)

        with open(filepath, "w") as f:
            f.write("Heart Disease Prediction Report\n")
            f.write("--------------------------------\n")
            f.write(f"Input Data: {features}\n")
            f.write(f"Prediction: {'Heart Disease Detected' if prediction == 1 else 'No Heart Disease'}\n")

        # -----------------------------

        if prediction == 1:
            return render_template("result_warning.html", report=filename)
        else:
            return render_template("result_success.html", report=filename)

    except Exception as e:
        return render_template("result.html", error=str(e))

# ---------------- RUN APP ----------------
if __name__ == "__main__":
    app.run(debug=True)
