from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load trained pipeline (with preprocessing)
model = joblib.load("gradient_boosting_insurance_pipeline.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        # Collect form data
        data = {
            "Age": int(request.form["Age"]),
            "Diabetes": request.form["Diabetes"],
            "BloodPressureProblems": request.form["BloodPressureProblems"],
            "AnyTransplants": request.form["AnyTransplants"],
            "AnyChronicDiseases": request.form["AnyChronicDiseases"],
            "Height": float(request.form["Height"]),
            "Weight": float(request.form["Weight"]),
            "KnownAllergies": request.form["KnownAllergies"],
            "HistoryOfCancerInFamily": request.form["HistoryOfCancerInFamily"],
            "NumberOfMajorSurgeries": int(request.form["NumberOfMajorSurgeries"])
        }

        # Convert to DataFrame for pipeline
        input_df = pd.DataFrame([data])

        # Predict premium
        premium = model.predict(input_df)[0]
        prediction = round(premium, 2)

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
