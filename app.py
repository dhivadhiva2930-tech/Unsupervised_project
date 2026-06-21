from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load pickle file - no fitting here
with open("model/kmeans_model.pkl", "rb") as file:
    data = pickle.load(file)

model = data["model"]
scaler = data["scaler"]
columns = data["columns"]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    population_density = float(request.form["population_density"])
    avg_income = float(request.form["avg_income"])
    internet_penetration = float(request.form["internet_penetration"])
    avg_rent = float(request.form["avg_rent"])
    air_quality_index = float(request.form["air_quality_index"])
    public_transport_score = float(request.form["public_transport_score"])
    happiness_score = float(request.form["happiness_score"])
    green_space_ratio = float(request.form["green_space_ratio"])

    input_data = pd.DataFrame([[
        population_density,
        avg_income,
        internet_penetration,
        avg_rent,
        air_quality_index,
        public_transport_score,
        happiness_score,
        green_space_ratio
    ]], columns=columns)

    input_scaled = scaler.transform(input_data)

    cluster = model.predict(input_scaled)[0]

    return render_template(
        "index.html",
        prediction_text=f"This city belongs to Cluster {cluster}"
    )


if __name__ == "__main__":
    app.run(debug=True)