"""Customer Feedback Sentiment Analysis using BiLSTM + Attention (TensorFlow/Keras)."""
import os, re, random, pickle
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Embedding, Bidirectional, LSTM, Dense,
                                     Dropout, Attention, GlobalAveragePooling1D,
                                     LayerNormalization)
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Relative paths so the project runs on any machine
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "data", "customer_feedback_diverse.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "customer_feedback_bilstm_attention.keras")
TOKENIZER_PATH = os.path.join(MODEL_DIR, "customer_feedback_tokenizer.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "customer_feedback_encoder.pkl")

MAX_WORDS = 15000
MAX_LENGTH = 80
EMBEDDING_DIM = 96
LSTM_UNITS = 64
BATCH_SIZE = 64
EPOCHS = 15

print("=" * 65)
print("CUSTOMER FEEDBACK SENTIMENT ANALYSIS")
print("BiLSTM + ATTENTION GENERALIZATION MODEL")
print("=" * 65)

data = pd.read_csv(DATASET_PATH, engine="python")
print("\nOriginal Dataset:", data.shape)
data = data[["feedback", "sentiment"]].copy().dropna()
data["feedback"] = data["feedback"].astype(str)
data["sentiment"] = data["sentiment"].astype(str).str.strip().str.lower()


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^a-zA-Z\s']", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


data["feedback"] = data["feedback"].apply(clean_text)
data = data[data["feedback"].str.len() > 2].reset_index(drop=True)
print("\nCleaned Dataset:", data.shape)
print("\nSentiment Distribution:")
print(data["sentiment"].value_counts())

encoder = LabelEncoder()
data["label"] = encoder.fit_transform(data["sentiment"])
class_names = list(encoder.classes_)
print("\nClasses:")
for i, name in enumerate(class_names):
    print(i, "=", name)

X = data["feedback"].astype(str).to_numpy(dtype=object)
y = data["label"].astype(int).to_numpy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=SEED, stratify=y_train)
print("\nDataset Split:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>",
                      filters='!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~')
tokenizer.fit_on_texts(X_train.tolist())
X_train_pad = pad_sequences(tokenizer.texts_to_sequences(X_train.tolist()),
                            maxlen=MAX_LENGTH, padding="post", truncating="post")
X_val_pad = pad_sequences(tokenizer.texts_to_sequences(X_val.tolist()),
                          maxlen=MAX_LENGTH, padding="post", truncating="post")
X_test_pad = pad_sequences(tokenizer.texts_to_sequences(X_test.tolist()),
                           maxlen=MAX_LENGTH, padding="post", truncating="post")
vocab_size = min(MAX_WORDS, len(tokenizer.word_index) + 1)
print("\nVocabulary Size:", vocab_size)

inputs = Input(shape=(MAX_LENGTH,))
x = Embedding(input_dim=vocab_size, output_dim=EMBEDDING_DIM, mask_zero=True)(inputs)
x = Bidirectional(LSTM(LSTM_UNITS, return_sequences=True, dropout=0.15))(x)
x = LayerNormalization()(x)
attention = Attention()([x, x])
x = GlobalAveragePooling1D()(attention)
x = Dense(96, activation="relu")(x)
x = Dropout(0.30)(x)
x = Dense(48, activation="relu")(x)
x = Dropout(0.20)(x)
outputs = Dense(len(class_names), activation="softmax")(x)

model = Model(inputs=inputs, outputs=outputs)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
print("\nMODEL ARCHITECTURE")
print("=" * 65)
model.summary()

early_stopping = EarlyStopping(monitor="val_loss", patience=3,
                               restore_best_weights=True, verbose=1)
reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1,
                              min_lr=0.00001, verbose=1)

print("\nTRAINING MODEL")
print("=" * 65)
history = model.fit(X_train_pad, y_train, validation_data=(X_val_pad, y_val),
                    epochs=EPOCHS, batch_size=BATCH_SIZE,
                    callbacks=[early_stopping, reduce_lr], verbose=1)
print("\nTRAINING COMPLETED")

print("\nMODEL PERFORMANCE")
print("=" * 65)
test_loss, test_accuracy = model.evaluate(X_test_pad, y_test, verbose=0)
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")
probabilities = model.predict(X_test_pad, verbose=0)
predictions = np.argmax(probabilities, axis=1)
print("\nClassification Report:")
print(classification_report(y_test, predictions, target_names=class_names, digits=4))
print("Final Test Accuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")

cm = confusion_matrix(y_test, predictions)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")
plt.title("Customer Feedback Confusion Matrix")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epoch"); plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()

plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()

os.makedirs(MODEL_DIR, exist_ok=True)
model.save(MODEL_PATH)
with open(TOKENIZER_PATH, "wb") as file:
    pickle.dump(tokenizer, file)
with open(ENCODER_PATH, "wb") as file:
    pickle.dump(encoder, file)
print("\nModel Saved Successfully")


def predict_sentiment(text):
    cleaned_text = clean_text(text)
    sequence = tokenizer.texts_to_sequences([cleaned_text])
    padded = pad_sequences(sequence, maxlen=MAX_LENGTH, padding="post", truncating="post")
    probs = model.predict(padded, verbose=0)[0]
    idx = np.argmax(probs)
    return encoder.inverse_transform([idx])[0], probs[idx] * 100


print("\n" + "=" * 65)
print("NEW CUSTOMER FEEDBACK PREDICTION")
print("=" * 65)
while True:
    user_feedback = input("\nEnter new customer feedback (type 'exit' to stop): ")
    if user_feedback.strip().lower() == "exit":
        print("\nProgram completed.")
        break
    if not user_feedback.strip():
        print("Please enter valid feedback.")
        continue
    sentiment, confidence = predict_sentiment(user_feedback)
    print("\nPredicted Sentiment:", sentiment.upper())
    print("Confidence:", round(confidence, 2), "%")
