# Next Word Prediction using LSTM

A Deep Learning project that predicts the next word in a sentence using an LSTM (Long Short-Term Memory) network trained on Shakespeare's *Hamlet*. The project includes a Streamlit web application for interactive next-word prediction.

---

## Demo

Enter a sequence of words such as:

```
To be or not to
```

Output:

```
be
```

*(Prediction depends on the trained model.)*

---

## Features

- Train an LSTM model for next-word prediction
- Text preprocessing and tokenization
- Sequence generation using n-grams
- Padding for fixed-length input sequences
- Early Stopping to prevent overfitting
- Interactive Streamlit web application
- Pre-trained model included

---

## Project Structure

```
LSTM RNN/
│── app.py                                         # Streamlit application
│── experiemnts.ipynb                              # Model training notebook
│── hamlet.txt                                     # Training dataset
│── tokenizer.pickle                               # Saved tokenizer
│── next_word_lstm.h5                              # Trained LSTM model
│── next_word_lstm_model_with_early_stopping.h5    # Model with Early Stopping
│── requirements.txt                               # Project dependencies
```

---

## Tech Stack

- Python
- TensorFlow / Keras
- NumPy
- Streamlit
- Scikit-learn

---

## Dataset

The model is trained on **Hamlet** by William Shakespeare.

The text is tokenized and converted into n-gram sequences to train the LSTM model for predicting the next word.

---

## Model Architecture

```
Embedding Layer
        │
        ▼
LSTM Layer
        │
        ▼
Dense Layer (Softmax)
        │
        ▼
Predicted Next Word
```

The model uses:

- Embedding Layer
- LSTM Layer
- Dense Output Layer with Softmax activation
- Categorical Crossentropy Loss
- Adam Optimizer
- Early Stopping during training

---

## Installation

### Clone the repository

```bash
git clone https://github.com/your-username/LSTM-RNN.git

cd LSTM-RNN
```

### Create a virtual environment

**Windows**

```bash
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS**

```bash
python3 -m venv venv
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## Run the Streamlit App

```bash
streamlit run app.py
```

The application will open in your browser.

---

## How It Works

1. Load the Shakespeare text.
2. Tokenize the text.
3. Generate n-gram input sequences.
4. Pad all sequences to equal length.
5. Train the LSTM model.
6. Save the trained model and tokenizer.
7. Load them in Streamlit.
8. Enter a sentence to predict the next word.

---

## Example

Input:

```
To be or not to
```

Prediction:

```
be
```

---

## Requirements

- Python 3.10 or 3.11
- TensorFlow 2.15
- Streamlit
- NumPy
- Scikit-learn
- Matplotlib

Install all dependencies using:

```bash
pip install -r requirements.txt
```

---

## Future Improvements

- Train on larger text corpora
- Support multiple next-word predictions (Top-K)
- Beam Search decoding
- Transformer-based language model
- Improve UI with prediction probabilities
- Deploy on Streamlit Community Cloud

---

## Learning Outcomes

This project demonstrates:

- Natural Language Processing (NLP)
- Text preprocessing
- Tokenization
- Sequence generation
- Padding sequences
- Word embeddings
- LSTM networks
- Next-word prediction
- Streamlit deployment
- Model serialization using Pickle

---

## Author

**Sahil Patil**