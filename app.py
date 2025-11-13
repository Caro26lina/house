from flask import Flask, jsonify, request
import joblib
import numpy as np

# ✅ Double underscores here
app = Flask(__name__)

# Load the trained model and R² score
model_data = joblib.load('linear_model.pkl')
model = model_data['model']
r2 = model_data['r2_score']

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    # ✅ Match your dataset column names (area, bedrooms)
    features = np.array([data['area'], data['bedrooms']]).reshape(1, -1)
    prediction = model.predict(features)[0]
    return jsonify({
        'Predicted Price': round(float(prediction), 2),
        'Model R2 Score': round(r2, 2)
    })

# ✅ Double underscores here too
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5002)
