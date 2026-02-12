from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load trained model
with open("customer_churn_model.pkl", "rb") as f:
    model_data = pickle.load(f)

model = model_data["model"]
feature_names = model_data["features_names"]

# Load encoders
with open("encoders.pkl", "rb") as f:
    encoders = pickle.load(f)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    input_data = {}

    for feature in feature_names:
        value = request.form.get(feature)

        # Encode categorical features
        if feature in encoders:
            value = encoders[feature].transform([value])[0]
        else:
            value = float(value)

        input_data[feature] = value

    input_df = pd.DataFrame([input_data])

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    result = "Customer Will Churn ❌" if prediction == 1 else "Customer Will Not Churn ✅"

    return render_template(
        "index.html",
        prediction_text=result,
        churn_probability=f"{probability:.2f}"
    )


if __name__ == "__main__":
    app.run(debug=True)
