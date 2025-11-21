"""
Enhanced Flask API for COVID-19 Misinformation Detection
Features: Better error handling, logging, validation, rate limiting, health checks
"""

from flask import Flask, request, jsonify, g
from flask_cors import CORS
import joblib
import os
import time
import logging
import re
from functools import wraps
from collections import defaultdict
from datetime import datetime
from covid_misinfo_classifier import FastMisinfoClassifier
from train_comprehensive_model import ChatGroqClassifier, EnsembleClassifier
import nltk

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('api.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app, resources={
    r"/*": {
        "origins": ["http://localhost:*", "https://twitter.com", "https://x.com"],
        "methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type"]
    }
})

# Configuration
class Config:
    MODEL_PATH = 'models/comprehensive_misinfo_model.pkl'
    TFIDF_PATH = 'models/comprehensive_tfidf_vectorizer.pkl'
    COUNT_PATH = 'models/comprehensive_count_vectorizer.pkl'
    MAX_TEXT_LENGTH = 5000
    RATE_LIMIT_REQUESTS = 100
    RATE_LIMIT_WINDOW = 60  # seconds
    CACHE_SIZE = 1000
    CACHE_TTL = 3600  # 1 hour

config = Config()

# Global variables
classifier = None
request_counts = defaultdict(list)
prediction_cache = {}

# Download NLTK data
try:
    nltk.download('vader_lexicon', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
except Exception as e:
    logger.warning(f"Failed to download NLTK data: {e}")

# Rate limiting decorator
def rate_limit(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        client_ip = request.remote_addr
        now = time.time()

        # Clean old requests
        request_counts[client_ip] = [
            req_time for req_time in request_counts[client_ip]
            if now - req_time < config.RATE_LIMIT_WINDOW
        ]

        # Check rate limit
        if len(request_counts[client_ip]) >= config.RATE_LIMIT_REQUESTS:
            logger.warning(f"Rate limit exceeded for {client_ip}")
            return jsonify({
                'error': 'Rate limit exceeded',
                'message': f'Maximum {config.RATE_LIMIT_REQUESTS} requests per {config.RATE_LIMIT_WINDOW} seconds'
            }), 429

        request_counts[client_ip].append(now)
        return fn(*args, **kwargs)

    return wrapper

# Request timing middleware
@app.before_request
def before_request():
    g.start_time = time.time()

@app.after_request
def after_request(response):
    if hasattr(g, 'start_time'):
        elapsed = time.time() - g.start_time
        response.headers['X-Response-Time'] = f'{elapsed:.3f}s'
        logger.info(f"{request.method} {request.path} - {response.status_code} - {elapsed:.3f}s")
    return response

# Error handlers
@app.errorhandler(400)
def bad_request(error):
    return jsonify({'error': 'Bad Request', 'message': str(error)}), 400

@app.errorhandler(500)
def internal_error(error):
    logger.error(f"Internal error: {error}")
    return jsonify({'error': 'Internal Server Error', 'message': 'An unexpected error occurred'}), 500

# Model loading
def load_model():
    """Load ML models with error handling"""
    global classifier

    try:
        logger.info("Loading models and vectorizers...")

        # Initialize FastMisinfoClassifier
        fast_classifier = FastMisinfoClassifier()

        if not all(os.path.exists(p) for p in [config.MODEL_PATH, config.TFIDF_PATH, config.COUNT_PATH]):
            logger.error("Model files not found")
            return False

        fast_classifier.model = joblib.load(config.MODEL_PATH)
        fast_classifier.tfidf_vectorizer = joblib.load(config.TFIDF_PATH)
        fast_classifier.count_vectorizer = joblib.load(config.COUNT_PATH)
        logger.info("FastMisinfoClassifier loaded successfully")

        # Try to load ChatGroq classifier
        chatgroq_api_key = os.environ.get("CHATGROQ_API_KEY")

        if chatgroq_api_key:
            try:
                chatgroq_classifier = ChatGroqClassifier(api_key=chatgroq_api_key)
                classifier = EnsembleClassifier(
                    [fast_classifier, chatgroq_classifier],
                    weights=[0.35, 0.65]
                )
                logger.info("Ensemble classifier created with ChatGroq")
            except Exception as e:
                logger.warning(f"Failed to load ChatGroq: {e}. Using FastMisinfoClassifier only")
                classifier = fast_classifier
        else:
            classifier = fast_classifier
            logger.info("Using FastMisinfoClassifier only")

        return True

    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        return False

# Opinion detection
def detect_opinion(text):
    """Detect if text expresses an opinion rather than facts"""
    if not text or not isinstance(text, str):
        return False, 0.0

    text_lower = text.lower()

    # Opinion indicators with weights
    opinion_patterns = {
        # Personal perspective (high weight)
        r'\b(i think|i believe|i feel|in my opinion|my opinion|personally|imo|imho)\b': 0.3,
        r'\b(i suspect|i doubt|i wonder|i assume|i guess)\b': 0.25,
        r'\b(in my view|from my perspective|my perspective|my take|my thoughts?)\b': 0.3,
        r'\b(seems? to me|appears? to me|looks? like to me)\b': 0.2,

        # Subjective modifiers (medium weight)
        r'\b(should|shouldn\'t|ought to|must|need to)\b': 0.15,
        r'\b(could|might|may|possibly|probably|maybe|perhaps)\b': 0.1,
        r'\b(likely|unlikely|doubtful|questionable)\b': 0.15,

        # Evaluative language (medium weight)
        r'\b(better|worse|best|worst|good|bad|great|terrible|awful|amazing)\b': 0.1,
        r'\b(right|wrong|correct|incorrect|mistaken|flawed)\b': 0.1,
        r'\b(unfortunate|fortunate|lucky|unlucky|sad|happy|glad|upset)\b': 0.1,

        # Hedging language (low weight)
        r'\b(somewhat|rather|quite|fairly|pretty|kind of|sort of)\b': 0.05,
        r'\b(seems?|appears?|tends? to|inclined? to)\b': 0.05,

        # First person expressions (high weight)
        r'\b(i\'d say|i\'d argue|i contend|i maintain|i hold that)\b': 0.25,
        r'\b(i prefer|i\'d rather|i wish|i hope|i want)\b': 0.2,

        # Uncertainty markers (medium weight)
        r'\b(allegedly|supposedly|reportedly|rumored?|claimed?)\b': 0.15,
        r'\b(uncertain|unclear|debatable|controversial)\b': 0.15,
    }

    # Calculate opinion score
    opinion_score = 0.0
    matched_patterns = []

    for pattern, weight in opinion_patterns.items():
        matches = re.findall(pattern, text_lower)
        if matches:
            opinion_score += weight * len(matches)
            matched_patterns.append(pattern)

    # Check for question format (indicates seeking opinion/discussion)
    if '?' in text:
        question_indicators = re.findall(r'\b(what do you think|do you think|should|would you|don\'t you think)\b', text_lower)
        if question_indicators:
            opinion_score += 0.2

    # Normalize score (cap at 1.0)
    opinion_score = min(opinion_score, 1.0)

    # Threshold for opinion classification
    is_opinion = opinion_score >= 0.3

    return is_opinion, opinion_score

# Input validation
def validate_text_input(text):
    """Validate text input"""
    if not text or not isinstance(text, str):
        return False, "Text must be a non-empty string"

    text = text.strip()
    if len(text) == 0:
        return False, "Text cannot be empty"

    if len(text) > config.MAX_TEXT_LENGTH:
        return False, f"Text too long (max {config.MAX_TEXT_LENGTH} characters)"

    return True, text

# Cache management
def get_cached_prediction(text):
    """Get prediction from cache"""
    cache_key = hash(text)
    if cache_key in prediction_cache:
        cached_item = prediction_cache[cache_key]
        if time.time() - cached_item['timestamp'] < config.CACHE_TTL:
            logger.info("Cache hit")
            return cached_item['result']
        else:
            del prediction_cache[cache_key]
    return None

def cache_prediction(text, result):
    """Cache prediction result"""
    if len(prediction_cache) >= config.CACHE_SIZE:
        # Remove oldest entries
        oldest_key = min(prediction_cache.keys(),
                        key=lambda k: prediction_cache[k]['timestamp'])
        del prediction_cache[oldest_key]

    cache_key = hash(text)
    prediction_cache[cache_key] = {
        'result': result,
        'timestamp': time.time()
    }

# API Routes

@app.route('/', methods=['GET'])
def home():
    """Health check and API info"""
    return jsonify({
        'status': 'ok',
        'message': 'COVID-19 Misinformation Detection API',
        'version': '2.0',
        'model_loaded': classifier is not None,
        'endpoints': {
            '/': 'API information',
            '/health': 'Detailed health check',
            '/predict': 'Single text prediction',
            '/predict/batch': 'Batch predictions',
            '/stats': 'API statistics'
        }
    })

@app.route('/health', methods=['GET'])
def health():
    """Detailed health check"""
    health_status = {
        'status': 'healthy' if classifier is not None else 'unhealthy',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': classifier is not None,
        'cache_size': len(prediction_cache),
        'uptime': time.time() - app.config.get('start_time', time.time())
    }

    status_code = 200 if classifier is not None else 503
    return jsonify(health_status), status_code

@app.route('/predict', methods=['POST'])
@rate_limit
def predict():
    """Predict misinformation for single text"""

    # Load model if not loaded
    if classifier is None:
        if not load_model():
            return jsonify({
                'error': 'Model not loaded',
                'prediction': 'unknown',
                'confidence': 0.0
            }), 503

    # Get and validate input
    data = request.get_json()
    if not data:
        return jsonify({'error': 'No JSON data provided'}), 400

    text = data.get('text')
    if not text:
        return jsonify({'error': 'Missing "text" field'}), 400

    valid, result = validate_text_input(text)
    if not valid:
        return jsonify({'error': result}), 400

    text = result

    # Get additional context
    context = data.get('context', {})
    author = context.get('author', 'Unknown')
    verified = context.get('verified', False)
    tweet_type = context.get('tweet_type', 'standard')
    engagement = context.get('engagement', {})

    # Create cache key with context
    cache_key = f"{text}_{author}_{tweet_type}"

    # Check cache
    cached_result = get_cached_prediction(cache_key)
    if cached_result:
        cached_result['cached'] = True
        return jsonify(cached_result)

    # Get options
    include_sentiment = data.get('include_sentiment', False)

    try:
        # Check for opinion
        is_opinion, opinion_score = detect_opinion(text)

        # Make prediction
        prediction = classifier.predict([text])[0]

        # Adjust prediction if opinion is detected
        if is_opinion:
            # Override prediction to opinion if score is high enough
            if opinion_score >= 0.5:
                prediction['prediction'] = 'opinion'
                prediction['explanation'].insert(0, f"Strong opinion detected (score: {opinion_score:.2f})")
            else:
                prediction['explanation'].insert(0, f"Opinion indicators detected (score: {opinion_score:.2f})")

        # Build response
        response = {
            'prediction': prediction['prediction'],
            'confidence': prediction['confidence'],
            'explanation': prediction['explanation'],
            'is_opinion': is_opinion,
            'opinion_score': round(opinion_score, 2),
            'classifier_used': 'Ensemble' if isinstance(classifier, EnsembleClassifier) else 'Fast',
            'cached': False,
            'timestamp': datetime.now().isoformat(),
            'context': {
                'author': author,
                'verified': verified,
                'tweet_type': tweet_type,
                'has_high_engagement': engagement.get('likes', 0) > 100 or engagement.get('retweets', 0) > 50
            }
        }

        # Add sentiment if requested
        if include_sentiment:
            from nltk.sentiment import SentimentIntensityAnalyzer
            sia = SentimentIntensityAnalyzer()
            sentiment_scores = sia.polarity_scores(text)

            if sentiment_scores['compound'] > 0.05:
                sentiment = 'positive'
            elif sentiment_scores['compound'] < -0.05:
                sentiment = 'negative'
            else:
                sentiment = 'neutral'

            response['sentiment'] = sentiment
            response['sentiment_scores'] = sentiment_scores

        # Cache result
        cache_prediction(cache_key, response)

        logger.info(f"Prediction: {prediction['prediction']} ({prediction['confidence']:.2f})")
        return jsonify(response)

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return jsonify({
            'error': 'Prediction failed',
            'message': str(e),
            'prediction': 'unknown',
            'confidence': 0.0
        }), 500

@app.route('/predict/batch', methods=['POST'])
@rate_limit
def predict_batch():
    """Predict misinformation for multiple texts"""

    if classifier is None:
        if not load_model():
            return jsonify({'error': 'Model not loaded'}), 503

    data = request.get_json()
    if not data:
        return jsonify({'error': 'No JSON data provided'}), 400

    texts = data.get('texts', [])
    if not texts or not isinstance(texts, list):
        return jsonify({'error': 'Missing or invalid "texts" field (must be list)'}), 400

    if len(texts) > 50:
        return jsonify({'error': 'Too many texts (max 50 per batch)'}), 400

    # Validate all texts
    validated_texts = []
    for i, text in enumerate(texts):
        valid, result = validate_text_input(text)
        if not valid:
            return jsonify({'error': f'Invalid text at index {i}: {result}'}), 400
        validated_texts.append(result)

    try:
        predictions = classifier.predict(validated_texts)

        results = []
        for i, pred in enumerate(predictions):
            results.append({
                'index': i,
                'text_preview': validated_texts[i][:100] + '...' if len(validated_texts[i]) > 100 else validated_texts[i],
                'prediction': pred['prediction'],
                'confidence': pred['confidence'],
                'explanation': pred['explanation']
            })

        return jsonify({
            'count': len(results),
            'predictions': results,
            'timestamp': datetime.now().isoformat()
        })

    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        return jsonify({
            'error': 'Batch prediction failed',
            'message': str(e)
        }), 500

@app.route('/stats', methods=['GET'])
def stats():
    """Get API statistics"""
    return jsonify({
        'cache_size': len(prediction_cache),
        'active_ips': len(request_counts),
        'model_type': 'Ensemble' if isinstance(classifier, EnsembleClassifier) else 'Fast',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/cache/clear', methods=['POST'])
def clear_cache():
    """Clear prediction cache"""
    prediction_cache.clear()
    logger.info("Cache cleared")
    return jsonify({'message': 'Cache cleared successfully'})

# Main
if __name__ == '__main__':
    app.config['start_time'] = time.time()

    # Load model at startup
    logger.info("Starting API server...")
    if load_model():
        logger.info("Model loaded successfully, starting server")
    else:
        logger.warning("Model not loaded, server will attempt to load on first request")

    # Run server
    app.run(
        debug=True,
        host='0.0.0.0',
        port=5001,
        threaded=True
    )
