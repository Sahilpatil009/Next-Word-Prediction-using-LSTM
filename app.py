import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Next Word Predictor",
    layout="centered"
)

# --- 2. GLASSMORPHISM CSS ---
# This CSS overrides default Streamlit styling to create the frosted glass effect
glass_css = """
<style>
/* Main App Background Gradient */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
    color: white;
}

/* Hide default top header background */
[data-testid="stHeader"] {
    background: rgba(0,0,0,0);
}

/* Glassmorphism Main Container */
.block-container {
    background: rgba(255, 255, 255, 0.1) !important;
    border-radius: 16px;
    box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.2);
    padding: 3rem !important;
    margin-top: 3rem;
    margin-bottom: 3rem;
}

/* Global text color override for visibility */
h1, h2, h3, p, label, .stMarkdown {
    color: #ffffff !important;
}

/* Glassmorphism Sidebar */
[data-testid="stSidebar"] {
    background: rgba(255, 255, 255, 0.05) !important;
    backdrop-filter: blur(15px) !important;
    -webkit-backdrop-filter: blur(15px) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.1) !important;
}

/* Glassmorphism Text Input */
.stTextInput input {
    background: rgba(255, 255, 255, 0.15) !important;
    color: white !important;
    border: 1px solid rgba(255, 255, 255, 0.3) !important;
    border-radius: 8px !important;
}
.stTextInput input::placeholder {
    color: rgba(255, 255, 255, 0.6) !important;
}

/* Glassmorphism Button */
.stButton>button {
    background: rgba(255, 255, 255, 0.15) !important;
    color: white !important;
    border: 1px solid rgba(255, 255, 255, 0.3) !important;
    backdrop-filter: blur(5px) !important;
    border-radius: 8px !important;
    transition: all 0.3s ease;
}
.stButton>button:hover {
    background: rgba(255, 255, 255, 0.25) !important;
    border: 1px solid rgba(255, 255, 255, 0.5) !important;
    transform: translateY(-2px);
}

/* Custom Output Box */
.glass-output {
    background: rgba(255, 255, 255, 0.15);
    border-left: 5px solid #4CAF50;
    padding: 15px;
    border-radius: 8px;
    margin-top: 20px;
    backdrop-filter: blur(5px);
    border: 1px solid rgba(255, 255, 255, 0.2);
}
</style>
"""
st.markdown(glass_css, unsafe_allow_html=True)

# --- 3. CACHE RESOURCES ---
@st.cache_resource
def load_resources():
    model = load_model('next_word_lstm.h5')
    with open('tokenizer.pkl', 'rb') as handle:
        tokenizer = pickle.load(handle)
    return model, tokenizer

model, tokenizer = load_resources()

# --- 4. PREDICTION FUNCTION ---
def predict_next_word(model, tokenizer, text, max_sequence_len):
    token_list = tokenizer.texts_to_sequences([text])[0]
    if len(token_list) >= max_sequence_len:
        token_list = token_list[-(max_sequence_len-1):]  
    
    token_list = pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')
    predicted = model.predict(token_list, verbose=0)
    predicted_word_index = np.argmax(predicted, axis=1)
    
    for word, index in tokenizer.word_index.items():
        if index == predicted_word_index:
            return word
    return None

# --- 5. STREAMLIT UI ---

with st.sidebar:
    st.header("About this App")
    st.write("This application uses a Long Short-Term Memory (LSTM) neural network to predict the next word in your sentence.")
    st.divider()
    st.write("Model details:")
    st.write("- Architecture: LSTM")
    st.write("- Feature: Early Stopping applied")

st.title("Next Word Predictor")
st.markdown("Type a partial sentence below and let the AI guess the next word.")

input_text = st.text_input(
    "Enter your sequence of words:", 
    placeholder="To be or not to...",
)

if st.button("Predict Next Word"):
    if input_text.strip() == "":
        st.warning("Please enter some text to get a prediction.")
    else:
        with st.spinner("Processing..."):
            max_sequence_len = model.input_shape[1] + 1  
            next_word = predict_next_word(model, tokenizer, input_text, max_sequence_len)
            
        if next_word:
            # Using custom HTML for the output to maintain the glassmorphism look
            output_html = f"""
            <div class="glass-output">
                <p style="margin: 0; font-size: 1.1em;"><strong>Predicted Next Word:</strong> {next_word}</p>
                <p style="margin: 5px 0 0 0; font-size: 0.9em; opacity: 0.8;">Complete Phrase: {input_text} {next_word}</p>
            </div>
            """
            st.markdown(output_html, unsafe_allow_html=True)
        else:
            st.error("Could not predict the next word. Please try a different phrase.")