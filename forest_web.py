from flask import Flask, request, render_template
import numpy as np
import pickle

# Load classifier, scaler, and label map
clf = pickle.load(open('classifier.pkl', 'rb'))
scaler = pickle.load(open('minmaxscaler.pkl', 'rb'))
label_map = pickle.load(open('label_map.pkl', 'rb'))

app = Flask(__name__)

@app.route('/')
def index():
    return render_template("website.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Extract inputs from form
        features = [
            float(request.form['Elevation']),
            float(request.form['Aspect']),
            float(request.form['Slope']),
            float(request.form['Horizontal_Distance_To_Hydrology']),
            float(request.form['Vertical_Distance_To_Hydrology']),
            float(request.form['Horizontal_Distance_To_Roadways']),
            float(request.form['Hillshade_9am']),
            float(request.form['Hillshade_Noon']),
            float(request.form['Hillshade_3pm']),
            float(request.form['Horizontal_Distance_To_Fire_Points'])
        ]

        
        for i in range(44):
            features.append(0)

        # Scale and predict
        scaled = scaler.transform([features])
        pred = clf.predict(scaled)[0]
        cover_name = label_map.get(pred, "Unknown")

        result = f"🌲 Predicted Forest Cover Type: {cover_name} (Class {pred})"

        return render_template("website.html", result=result, inputs=features)

    except Exception as e:
        return render_template("website.html", result=f"❌ Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)
