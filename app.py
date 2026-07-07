from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load model
model = joblib.load("insurance_claim_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = pd.DataFrame({
            "Gender":[request.form["Gender"]],
            "Age":[int(request.form["Age"])],
            "Driving_License":[int(request.form["Driving_License"])],
            "Region_Code":[float(request.form["Region_Code"])],
            "Previously_Insured":[int(request.form["Previously_Insured"])],
            "Vehicle_Age":[request.form["Vehicle_Age"]],
            "Vehicle_Damage":[request.form["Vehicle_Damage"]],
            "Annual_Premium":[float(request.form["Annual_Premium"])],
            "Policy_Sales_Channel":[float(request.form["Policy_Sales_Channel"])],
            "Vintage":[int(request.form["Vintage"])]
        })

        prediction = model.predict(data)[0]

        probability = model.predict_proba(data)[0][1]

        if prediction == 1:
            result = "Customer is Interested in Vehicle Insurance"
        else:
            result = "Customer is Not Interested in Vehicle Insurance"

        return render_template(
            "index.html",
            prediction=result,
            probability=round(probability*100,2)
        )

    except Exception as e:
        return f"<h2>Error</h2><pre>{e}</pre>"


if __name__ == "__main__":
    app.run(debug=True)