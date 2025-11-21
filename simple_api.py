from flask import Flask, request, jsonify
from flask_cors import CORS
import re

app = Flask(__name__)
CORS(app)

def simple_classify(text):
    """Simple rule-based classifier for testing"""
    text_lower = text.lower()

    # COVID keywords
    covid_keywords = ['covid', 'coronavirus', 'vaccine', 'pandemic', 'lockdown', 'mask']
    has_covid = any(keyword in text_lower for keyword in covid_keywords)

    # Opinion indicators
    opinion_words = ['i think', 'i believe', 'in my opinion', 'i feel', 'personally']
    is_opinion = any(word in text_lower for word in opinion_words)

    # Misinformation indicators (simple heuristics)
    misinfo_indicators = ['hoax', 'conspiracy', 'fake', 'they don\'t want you to know', 'microchip', '5g']
    has_misinfo_signals = any(indicator in text_lower for indicator in misinfo_indicators)

    # Determine prediction
    if not has_covid:
        prediction = 'non_covid'
        confidence = 0.85
        explanation = ["This content does not appear to be related to COVID-19."]
    elif has_misinfo_signals:
        prediction = 'fake'
        confidence = 0.75
        explanation = ["This content contains potential misinformation indicators."]
    elif is_opinion:
        prediction = 'real'
        confidence = 0.65
        explanation = ["This appears to be an opinion rather than a factual claim."]
    else:
        prediction = 'real'
        confidence = 0.70
        explanation = ["This appears to be factual content about COVID-19."]

    return {
        'prediction': prediction,
        'confidence': confidence,
        'explanation': explanation,
        'isOpinion': is_opinion,
        'is_covid_related': has_covid
    }

@app.route('/', methods=['GET'])
def home():
    return jsonify({
        'status': 'ok',
        'message': 'Simple Misinformation Detection API is running (Test Mode)'
    })

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    if not data or 'text' not in data:
        return jsonify({
            'error': 'No text provided',
            'prediction': 'unknown',
            'confidence': 0.0
        }), 400

    text = data['text']
    result = simple_classify(text)

    return jsonify(result)

if __name__ == '__main__':
    print("Starting Simple Test API on port 5001...")
    print("This is a simplified version for testing the extension.")
    print("To use the full ML model, train it first and use api.py instead.")
    app.run(debug=True, host='0.0.0.0', port=5001)
