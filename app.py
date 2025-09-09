from flask import Flask, render_template, request
import pickle
import numpy as np

with open("digit_classifier.pkl", "rb") as f:
    model = pickle.load(f)

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    
    values = [float(x) for x in request.form.values()]
    input_data = np.array(values).reshape(1, -1)

    prediction = model.predict(input_data)[0]

    return render_template('index.html', prediction_text=f"Predicted Digit: {prediction}")

if __name__ == "__main__":
    app.run(debug=True)
