# LSTM Sequence Prediction System

An end-to-end LSTM-based next word prediction system developed for the Deep Learning (PEC) Assignment. This project includes a trained model on Shakespeare's Hamlet, a FastAPI backend, and multiple interactive frontends.

## 📁 Project Structure

- `api/`: FastAPI backend and modern Web UI.
- `data/`: Dataset storage and documentation.
- `model/`: Trained LSTM model (`.h5`) and Tokenizer (`.pkl`).
- `notebook/`: Training pipeline and mathematical explanations.
- `streamlit_app.py`: Interactive Streamlit dashboard.
- `requirements.txt`: Project dependencies.

---

## 🚀 Execution Instructions

### 1. Prerequisites
Ensure you have Python installed. It is recommended to use a virtual environment.

### 2. Install Dependencies
Run the following command in the project root:
```bash
pip install -r requirements.txt
```

### 3. Start the Backend API
The FastAPI server manages the model inference and serves the web UI.
```bash
uvicorn api.main:app --reload
```
- **Web UI**: Access at [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
- **API Docs**: Access at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 4. Start the Streamlit Dashboard (Recommended for Viva)
In a **separate terminal**, run the Streamlit client:
```bash
streamlit run streamlit_app.py
```
- **Dashboard**: Access at [http://localhost:8501](http://localhost:8501)

---

## 🧠 Model Details
- **Architecture**: LSTM (Long Short-Term Memory)
- **Dataset**: Shakespeare's Hamlet
- **Vocabulary Size**: ~4,800 unique tokens
- **Context Window**: 14 words
- **Framework**: TensorFlow / Keras

## 📝 Features
- **Real-time Prediction**: Generates stylistic text completions.
- **Academic Theory**: Built-in explanations of LSTM gates and sequence learning.
- **Glassmorphism UI**: High-end modern web interface.
- **Robustness**: "Mock Mode" included for demonstration on lightweight systems.
