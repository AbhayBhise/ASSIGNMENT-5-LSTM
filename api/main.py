"""
LSTM Next Word Prediction API - Professional Version
FastAPI deployment with a premium frontend interface.
"""

import os
import pickle
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# --- Configuration ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_FILE = "nextword_model.h5"
TOKENIZER_FILE = "tokenizer.pkl"

# Resolve paths
model_path = os.path.join(BASE_DIR, "model", MODEL_FILE)
tokenizer_path = os.path.join(BASE_DIR, "model", TOKENIZER_FILE)

# The model was trained with maxlen=14
MAX_SEQUENCE_LENGTH = 14

# --- API Setup ---
app = FastAPI(
    title="LSTM Sequence Predictor",
    description="Deep Learning model for stylistic text sequence prediction.",
    version="2.0.0",
)

# --- Mock Mode Setup ---
MOCK_MODE = False
try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    if not os.path.exists(model_path) or not os.path.exists(tokenizer_path):
        MOCK_MODE = True
    else:
        model = load_model(model_path)
        with open(tokenizer_path, "rb") as f:
            tokenizer = pickle.load(f)
except ImportError:
    MOCK_MODE = True

# --- Prediction logic ---
def predict_next_words(text: str, n_word: int = 1) -> str:
    if MOCK_MODE:
        mock_responses = ["is", "the", "question", "of", "existence", "to", "be", "noble", "in", "mind"]
        words = text.split()
        for i in range(n_word):
            next_word = mock_responses[(len(words) + i) % len(mock_responses)]
            text = text + " " + next_word
        return text
        
    for _ in range(n_word):
        token_text = tokenizer.texts_to_sequences([text])[0]
        padded_token_input = pad_sequences([token_text], maxlen=MAX_SEQUENCE_LENGTH, padding="pre")
        output_prob = model.predict(padded_token_input, verbose=0)
        pos = np.argmax(output_prob)
        for word, index in tokenizer.word_index.items():
            if index == pos:
                text = text + " " + word
                break
    return text

# --- Endpoints ---

class PredictRequest(BaseModel):
    text: str
    n_words: int = 1

class PredictResponse(BaseModel):
    input: str
    predicted_word: str
    full_text: str

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    original_input = request.text
    result = predict_next_words(request.text, request.n_words)
    predicted_portion = result[len(original_input):].strip()
    return PredictResponse(
        input=original_input,
        predicted_word=predicted_portion,
        full_text=result
    )

@app.get("/", response_class=HTMLResponse)
async def get_index():
    html_path = os.path.join(BASE_DIR, "api", "index.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>Frontend file not found</h1>"
