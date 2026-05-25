import sys
from pathlib import Path
import os
import logging
import pickle
from typing import List
from fastapi import FastAPI, HTTPException, Body
from fastapi.responses import JSONResponse
from api.schema.user_input import user_input
from src.data_preprocessing import transform_text

BASE_DIR = Path(__file__).resolve().parent.parent
log_dir = os.path.join(BASE_DIR,'logs')
os.makedirs(log_dir, exist_ok=True)

THRESHOLD = 0.5

# Logger configuration
logger = logging.getLogger('API')
logger.setLevel(logging.DEBUG)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)

log_file_path = os.path.join(log_dir, 'api.log')
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel(logging.DEBUG)

formatter = logging.Formatter('%(asctime)s - %(filename)s - %(levelname)s - %(lineno)d -  %(module)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)

MODEL_VERSION = "1.0.0"
MODEL_PATH = BASE_DIR / "models" / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "vectorizer.pkl"

app = FastAPI(
    title="Spam Classification API",
    description=(
        "A production-ready REST API for detecting spam credit messages, emails, and SMS."
    ),
    version="1.0.0",
    contact={
        "name": "Moksh",
        "email": "moksh1326@gmail.com",
    }
)

try:
    logger.debug('Loading model and vectorizer...')
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)

    with open(VECTORIZER_PATH, 'rb') as f:
        vectorizer = pickle.load(f)
    logger.info('Model and vectorizer loaded successfully.')
except Exception as e:
    logger.error('Failed to load model or vectorizer: %s', e)
    raise RuntimeError(f"Startup failed: {e}")

@app.get('/')
def home():
    return {'message': 'Welcome to the Spam Classification API'}

@app.get('/health')
def health_check():
    return {
        'status': 'OK',
        'version': MODEL_VERSION,
    }

@app.post('/predict')
def predict(userdata: user_input = Body(
    ...,
    openapi_examples={
        "example_spam": {
            "summary": "A spam message",
            "value": {
                "text": "URGENT! You have won a 1-week FREE membership to our prize club! Click here to claim your reward."
            }
        },
        "example_ham": {
            "summary": "A normal message",
            "value": {
                "text": "Hey, are we still meeting for lunch today? Let me know."
            }
        }
    }
)):
    try:
        logger.info('Received request for single prediction.')
        # Preprocess text
        cleaned_text = transform_text(userdata.text)

        # Vectorize text
        vectorized_text = vectorizer.transform([cleaned_text]).toarray()

        # Predict probability
        proba = float(model.predict_proba(vectorized_text)[0][1])
        threshold = THRESHOLD
        prediction = int(proba >= threshold)
        
        conf = proba if prediction == 1 else (1.0 - proba)
        
        logger.info('Single prediction complete. Label: %s, Confidence: %.4f', "spam" if prediction == 1 else "ham", conf)

        return JSONResponse(status_code=200, content={
            "prediction": prediction,
            "label": "spam" if prediction == 1 else "ham",
            "confidence": round(conf, 4),
            "threshold_used": threshold
        })

    except Exception as e:
        logger.error('Error during single prediction: %s', e)
        raise HTTPException(status_code=500, detail='internal server error')

@app.post('/predict/batch')
def predict_batch(users: List[user_input] = Body(
    ...,
    openapi_examples={
        "example_batch_mixed": {
            "summary": "A mixed batch of spam and normal messages",
            "value": [
                {
                    "text": "URGENT! You have won a 1-week FREE membership to our prize club! Click here to claim your reward."
                },
                {
                    "text": "Hey, are we still meeting for lunch today? Let me know."
                },
                {
                    "text": "Get a brand new iPhone now for free! No catches, reply YES to opt in."
                },
                {
                    "text": "K, wat s tht incident?"
                }
            ]
        }
    }
)):
    try:
        logger.info('Received request for batch prediction. Batch size: %d', len(users))
        # Preprocess all texts in the batch
        cleaned_texts = [transform_text(u.text) for u in users]
        
        # Vectorize all texts at once
        vectorized_texts = vectorizer.transform(cleaned_texts).toarray()
        
        # Predict all texts at once
        probas = model.predict_proba(vectorized_texts)[:, 1]
        threshold = THRESHOLD
        
        results = []
        for proba in probas:
            prediction = int(proba >= threshold)
            conf = float(proba) if prediction == 1 else float(1.0 - proba)
            results.append({
                "prediction": prediction,
                "label": "spam" if prediction == 1 else "ham",
                "confidence": round(conf, 4)
            })

        logger.info('Batch prediction complete. Successfully classified %d messages.', len(users))

        return JSONResponse(status_code=200, content={
            "results": results,
            "threshold_used": threshold
        })

    except Exception as e:
        logger.error('Error during batch prediction: %s', e)
        raise HTTPException(status_code=500, detail='internal server error')


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=port,
        reload=False,
        log_level="info"
    )
