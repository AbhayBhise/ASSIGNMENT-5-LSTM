# Sequence Prediction System using LSTM

This project is an end-to-end implementation of a next-word prediction system, utilizing Long Short-Term Memory (LSTM) neural networks. It features a complete pipeline from raw text preprocessing and model training to a production-ready API deployment and interactive dashboards.

## Project Structure

```text
lstm_project/
│
├── data/
│   ├── shakespeare-hamlet.txt   ← Training dataset
│   └── README.md                ← Dataset documentation
│
├── model/
│   ├── nextword_model.h5        ← Trained LSTM model
│   └── tokenizer.pkl            ← Saved Keras Tokenizer
│
├── notebook/
│   └── training.ipynb           ← Research and training pipeline
│
├── api/
│   ├── main.py                  ← FastAPI deployment script
│   └── index.html               ← Modern Glassmorphism UI
│
├── requirements.txt             ← Project dependencies
└── streamlit_app.py             ← Interactive Streamlit Dashboard
```

## Frontend Options

This project offers two distinct ways to interact with the AI model:

### 1. Modern Web UI (Glassmorphism)
Served directly by the FastAPI backend. It features a premium, animated design perfect for web-based demonstrations.
- **Access at**: `http://127.0.0.1:8000/`

### 2. Streamlit Dashboard (Client-Server)
A dedicated Python-based dashboard that connects to the API. It includes a built-in **Theory Section** for viva references and displays the raw JSON response alongside the prediction.
- **Access at**: Run `streamlit run streamlit_app.py`

---

## Implementation Highlights

### 1. Model Architecture (LSTM)
The system uses a sequential neural network:
- **Embedding Layer**: Maps word indices to 100-dimensional dense vectors.
- **LSTM Layer**: A hidden layer with 150 units to learn long-term sequence dependencies.
- **Dense Output Layer**: A Softmax layer spanning the entire vocabulary to predict word probabilities.

### 2. Preprocessing & Training
- The model is trained on **Shakespeare's Hamlet**, creating N-gram sequences for context learning.
- Sequences are padded to a fixed length of **14** for consistent input shapes.

---

## Getting Started

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Start the Backend (FastAPI)
```bash
uvicorn api.main:app --reload
```

### Step 3: Start the Frontend (Streamlit)
Open a new terminal and run:
```bash
streamlit run streamlit_app.py
```
