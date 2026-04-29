import streamlit as st
import requests
import json

# --- Page Configuration ---
st.set_page_config(
    page_title="LSTM Next Word Predictor",
    page_icon="🤖",
    layout="centered"
)

# --- Custom Styling ---
st.markdown("""
    <style>
    .main {
        background-color: #0f172a;
        color: white;
    }
    .stTextInput > div > div > input {
        background-color: #1e293b;
        color: white;
        border-radius: 10px;
    }
    .predicted-text {
        font-size: 24px;
        font-weight: bold;
        color: #22d3ee;
        padding: 20px;
        background: rgba(34, 211, 238, 0.1);
        border-radius: 15px;
        border-left: 5px solid #22d3ee;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Header ---
st.title("🤖 LSTM Sequence Prediction System")
st.subheader("Academic Assignment: Deep Learning Series")

# --- Theory Section (Collapsible) ---
with st.expander("📖 Explain LSTM Mathematical Model (Viva Reference)"):
    st.markdown("""
    ### LSTM Architecture
    The model uses **Long Short-Term Memory (LSTM)** units to learn long-range dependencies in text.
    
    *   **Forget Gate**: Decides what to discard from the previous cell state.
    *   **Input Gate**: Updates the cell state with new information.
    *   **Output Gate**: Determines the next hidden state.
    
    **Significance**: Prevents the vanishing gradient problem, allowing the model to remember context from the beginning of a sentence.
    """)

# --- Sidebar Configuration ---
st.sidebar.header("Configuration")
api_url = st.sidebar.text_input("FastAPI URL", value="http://127.0.0.1:8000/predict")
num_words = st.sidebar.slider("Words to Predict", min_value=1, max_value=10, value=3)

# --- Main Interface ---
st.write("---")
seed_text = st.text_input("Enter your seed text:", placeholder="e.g. To be or not")

if st.button("Generate Prediction ✨"):
    if seed_text:
        with st.spinner("🧠 AI is thinking..."):
            try:
                # Call the FastAPI backend
                payload = {
                    "text": seed_text,
                    "n_words": num_words
                }
                response = requests.post(api_url, json=payload)
                
                if response.status_code == 200:
                    data = response.json()
                    st.success("Generation Complete!")
                    
                    st.markdown("### Result:")
                    st.markdown(f'<div class="predicted-text">{data["input"]} <span style="color: #f8fafc; opacity: 0.7;">...</span> {data["predicted_word"]}</div>', unsafe_allow_html=True)
                    
                    st.json({
                        "Original Input": data["input"],
                        "Prediction": data["predicted_word"],
                        "Full Sequence": data["full_text"]
                    })
                else:
                    st.error(f"Error: API returned status code {response.status_code}")
            except Exception as e:
                st.error(f"Connection Failed: {e}")
                st.info("💡 Make sure your FastAPI server is running with: uvicorn api.main:app --reload")
    else:
        st.warning("Please enter some text first!")

# --- Footer ---
st.write("---")
st.caption("Deep Learning PEC | Assignment 5 | LSTM Text Prediction")
