from flask import Flask, render_template, request
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

# -------- LOAD GLOBAL MODEL --------
MODEL_PATH = os.path.join(BASE_DIR, "models", "global_model.h5")
model = load_model(MODEL_PATH)

# -------- SCALER (fit on training data) --------
data_path = os.path.join(BASE_DIR, "data", "train.csv")
df = pd.read_csv(data_path)
X_train = df.drop("Outcome", axis=1).values

scaler = StandardScaler()
scaler.fit(X_train)

# -------- ROUTES --------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["GET", "POST"])
def predict_page():
    result = None
    probability = None

    if request.method == "POST":
        features = [
            float(request.form["Pregnancies"]),
            float(request.form["Glucose"]),
            float(request.form["BloodPressure"]),
            float(request.form["SkinThickness"]),
            float(request.form["Insulin"]),
            float(request.form["BMI"]),
            float(request.form["DiabetesPedigreeFunction"]),
            float(request.form["Age"]),
        ]

        X = np.array(features).reshape(1, -1)
        X_scaled = scaler.transform(X)

        prob = model.predict(X_scaled)[0][0]

        result = "Diabetic" if prob >= 0.5 else "Non-Diabetic"
        probability = round(float(prob), 4)

    return render_template(
        "predict.html",
        result=result,
        probability=probability
    )

@app.route("/comparison")
def comparison_page():
    return render_template("comparison.html")

@app.route("/iid-non-iid")
def iid_page():
    return render_template("iid_non_iid.html")

if __name__ == "__main__":
    print("Starting Flask server...")
    app.run(debug=True)
