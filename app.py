from flask import Flask, request, jsonify, render_template
import numpy as np
import pickle

# Load saved model and scaler
model = pickle.load(open("model.save", "rb"))
scaler = pickle.load(open("transform.save", "rb"))

app = Flask(__name__, template_folder="templates")

@app.route("/")
def home():
    return render_template("html file.html")

@app.route("/manual_predict", methods=["GET", "POST"])
def manual_predict():
    prediction_text = None

    if request.method == "POST":
        try:
            # Map form fields to feature values (order must match training X)
            ambient_temp = float(request.form["ambient_temp"])
            coolant_temp = float(request.form["coolant_temp"])
            voltage_d = float(request.form["voltage_d"])
            voltage_q = float(request.form["voltage_q"])
            motor_speed = float(request.form["motor_speed"])
            current_d = float(request.form["current_d"])
            current_q = float(request.form["current_q"])

            features = [ambient_temp, coolant_temp, voltage_d, voltage_q, motor_speed, current_d, current_q]

            X = np.array([features])
            X_scaled = scaler.transform(X)
            y_pred = model.predict(X_scaled)[0]

            prediction_text = f"Predicted rotor (PM surface) temperature: {y_pred:.2f}"
        except Exception as e:
            prediction_text = f"Error: {str(e)}"

    return render_template("Manual_predict.html", prediction_text=prediction_text)

@app.route("/sensor_predict", methods=["GET", "POST"])
def sensor_predict():
    data = None
    prediction_text = None

    if request.method == "POST":
        data = request.form.get("data", "")

        try:
            values = [float(x.strip()) for x in data.split(",") if x.strip()]
            if len(values) != model.coef_.shape[0]:
                prediction_text = f"Expected {model.coef_.shape[0]} values, got {len(values)}. Check your CSV column order."
            else:
                X = np.array([values])
                X_scaled = scaler.transform(X)
                y_pred = model.predict(X_scaled)[0]
                prediction_text = f"Predicted rotor temperature: {y_pred:.2f}"
        except ValueError:
            prediction_text = "Invalid input. Enter comma-separated numbers only."
        except Exception as e:
            prediction_text = f"Error: {str(e)}"

    return render_template("sensor_predict.html", data=data, prediction_text=prediction_text)

if __name__ == "__main__":
    app.run(debug=True)