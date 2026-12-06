"""Streamlit demo: Customer Feedback Sentiment Analysis (BiLSTM + Attention).

If saved model files exist in model/, they are loaded. Otherwise the model is
trained once from data/customer_feedback_diverse.csv (takes a few minutes) and cached.
"""
import os, re, random, pickle
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (Input, Embedding, Bidirectional, LSTM, Dense,
                                     Dropout, Attention, GlobalAveragePooling1D,
                                     LayerNormalization)
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

SEED = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "data", "customer_feedback_diverse.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "customer_feedback_bilstm_attention.keras")
TOKENIZER_PATH = os.path.join(MODEL_DIR, "customer_feedback_tokenizer.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "customer_feedback_encoder.pkl")

MAX_WORDS, MAX_LENGTH, EMBEDDING_DIM, LSTM_UNITS = 15000, 80, 96, 64
BATCH_SIZE, EPOCHS = 64, 15


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^a-zA-Z\s']", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def train_model():
    random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
    data = pd.read_csv(DATASET_PATH, engine="python")
    data = data[["feedback", "sentiment"]].dropna().copy()
    data["sentiment"] = data["sentiment"].astype(str).str.strip().str.lower()
    data["feedback"] = data["feedback"].astype(str).apply(clean_text)
    data = data[data["feedback"].str.len() > 2].reset_index(drop=True)

    encoder = LabelEncoder()
    y = encoder.fit_transform(data["sentiment"])
    X = data["feedback"].to_numpy(dtype=object)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED, stratify=y)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.15, random_state=SEED, stratify=y_tr)

    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>",
                          filters='!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~')
    tokenizer.fit_on_texts(X_tr.tolist())
    pad = lambda a: pad_sequences(tokenizer.texts_to_sequences(a.tolist()),
                                  maxlen=MAX_LENGTH, padding="post", truncating="post")
    vocab_size = min(MAX_WORDS, len(tokenizer.word_index) + 1)

    inputs = Input(shape=(MAX_LENGTH,))
    x = Embedding(vocab_size, EMBEDDING_DIM, mask_zero=True)(inputs)
    x = Bidirectional(LSTM(LSTM_UNITS, return_sequences=True, dropout=0.15))(x)
    x = LayerNormalization()(x)
    x = GlobalAveragePooling1D()(Attention()([x, x]))
    x = Dropout(0.30)(Dense(96, activation="relu")(x))
    x = Dropout(0.20)(Dense(48, activation="relu")(x))
    outputs = Dense(len(encoder.classes_), activation="softmax")(x)
    model = Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(pad(X_tr), y_tr, validation_data=(pad(X_va), y_va),
              epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0,
              callbacks=[EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
                         ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, min_lr=1e-5)])
    try:
        os.makedirs(MODEL_DIR, exist_ok=True)
        model.save(MODEL_PATH)
        pickle.dump(tokenizer, open(TOKENIZER_PATH, "wb"))
        pickle.dump(encoder, open(ENCODER_PATH, "wb"))
    except Exception:
        pass  # saving is optional (e.g. read-only hosting)
    return model, tokenizer, encoder


@st.cache_resource(show_spinner="Loading model (first run may take a few minutes)...")
def get_artifacts():
    if all(os.path.exists(p) for p in (MODEL_PATH, TOKENIZER_PATH, ENCODER_PATH)):
        model = load_model(MODEL_PATH)
        tokenizer = pickle.load(open(TOKENIZER_PATH, "rb"))
        encoder = pickle.load(open(ENCODER_PATH, "rb"))
        return model, tokenizer, encoder
    return train_model()


def predict(text, model, tokenizer, encoder):
    seq = tokenizer.texts_to_sequences([clean_text(text)])
    padded = pad_sequences(seq, maxlen=MAX_LENGTH, padding="post", truncating="post")
    probs = model.predict(padded, verbose=0)[0]
    return encoder.classes_, probs


st.set_page_config(page_title="Customer Feedback Sentiment Analysis", page_icon="💬")
st.title("💬 Customer Feedback Sentiment Analysis")
st.caption("BiLSTM + Attention model built with TensorFlow/Keras. Classifies feedback as Positive, Negative or Neutral.")

model, tokenizer, encoder = get_artifacts()

examples = {
    "Choose an example...": "",
    "Negative": "The battery drains very quickly and I am disappointed with the product.",
    "Positive": "I love this product. It works perfectly and the quality is excellent.",
    "Neutral": "The package arrived yesterday and contains the charger and manual.",
}
choice = st.selectbox("Try an example", list(examples.keys()))
text = st.text_area("Enter customer feedback", value=examples[choice], height=130)

if st.button("Predict sentiment", type="primary"):
    if not text.strip():
        st.warning("Please enter some feedback.")
    else:
        classes, probs = predict(text, model, tokenizer, encoder)
        top = int(np.argmax(probs))
        label = classes[top].upper()
        icon = {"POSITIVE": "😊", "NEGATIVE": "😞", "NEUTRAL": "😐"}.get(label, "")
        st.subheader(f"{icon} {label}")
        st.metric("Confidence", f"{probs[top] * 100:.2f}%")
        st.bar_chart(pd.DataFrame({"Probability": probs}, index=[c.capitalize() for c in classes]))

st.markdown("---")
st.caption("Mini project by S. Rakshini · Mount Zion College of Engineering and Technology")
