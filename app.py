"""Customer Feedback Sentiment Analysis - professional Streamlit app.

BiLSTM + Attention (TensorFlow/Keras). Features: single prediction with word-level
explanation, batch CSV analysis, model performance dashboard, dataset explorer.

If saved model files exist in model/, they are loaded. Otherwise the model is trained
once from the dataset (a few minutes) and cached.
"""
import os, re, io, html, random, pickle
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (Input, Embedding, Bidirectional, LSTM, Dense,
                                     Dropout, Attention, GlobalAveragePooling1D,
                                     LayerNormalization)
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

try:  # general-purpose English sentiment lexicon used as a cross-check
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _VADER = SentimentIntensityAnalyzer()
except Exception:
    _VADER = None

# ----------------------------------------------------------------- config
LEX_STRONG = 0.30  # |compound| at or above this counts as a strong lexicon signal
SEED = 42
CSV_NAME = "customer_feedback_diverse.csv"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "customer_feedback_bilstm_attention.keras")
TOKENIZER_PATH = os.path.join(MODEL_DIR, "customer_feedback_tokenizer.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "customer_feedback_encoder.pkl")
META_PATH = os.path.join(MODEL_DIR, "customer_feedback_meta.pkl")

MAX_WORDS, MAX_LENGTH, EMBEDDING_DIM, LSTM_UNITS = 15000, 80, 96, 64
BATCH_SIZE, EPOCHS = 64, 15
MAX_BATCH_ROWS = 5000

COLORS = {"positive": "#16a34a", "negative": "#dc2626", "neutral": "#64748b"}
ICONS = {"positive": "😊", "negative": "😞", "neutral": "😐"}
STOPWORDS = set("""a an the and or but if of to in on at for with from by is are was were be been it its this that
these those i me my we our you your he she they them his her their as so not no very just have has had do does did
will would can could than then there here also too about into over after before up down out am""".split())

EXAMPLES = {
    "Negative example": "The battery drains very quickly and I am disappointed with the product.",
    "Positive example": "I love this product. It works perfectly and the quality is excellent.",
    "Neutral example": "The package arrived yesterday and contains the charger and manual.",
    "Mixed example": "The phone looks beautiful but the battery drains very quickly.",
}


# ----------------------------------------------------------------- data
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^a-zA-Z\s']", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def find_dataset():
    for p in (os.path.join(BASE_DIR, "data", CSV_NAME), os.path.join(BASE_DIR, CSV_NAME)):
        if os.path.exists(p):
            return p
    return None


@st.cache_data(show_spinner=False)
def load_clean_data():
    path = find_dataset()
    if path is None:
        return None, 0
    raw = pd.read_csv(path, engine="python")
    raw_rows = len(raw)
    df = raw[["feedback", "sentiment"]].dropna().copy()
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()
    df["feedback"] = df["feedback"].astype(str).apply(clean_text)
    df = df[df["feedback"].str.len() > 2].reset_index(drop=True)
    return df, raw_rows


# ----------------------------------------------------------------- model
def build_model(vocab_size, n_classes):
    inputs = Input(shape=(MAX_LENGTH,))
    x = Embedding(vocab_size, EMBEDDING_DIM, mask_zero=True)(inputs)
    x = Bidirectional(LSTM(LSTM_UNITS, return_sequences=True, dropout=0.15))(x)
    x = LayerNormalization()(x)
    x = GlobalAveragePooling1D()(Attention()([x, x]))
    x = Dropout(0.30)(Dense(96, activation="relu")(x))
    x = Dropout(0.20)(Dense(48, activation="relu")(x))
    outputs = Dense(n_classes, activation="softmax")(x)
    model = Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def train_model():
    random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
    df, raw_rows = load_clean_data()
    cleaned_rows = len(df)
    # Remove exact duplicate feedback so identical texts cannot land in both
    # train and test sets (this gives an honest accuracy figure).
    df = df.drop_duplicates(subset="feedback").reset_index(drop=True)
    unique_rows = len(df)

    encoder = LabelEncoder()
    y = encoder.fit_transform(df["sentiment"])
    X = df["feedback"].to_numpy(dtype=object)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED, stratify=y)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.15, random_state=SEED, stratify=y_tr)

    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>",
                          filters='!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~')
    tokenizer.fit_on_texts(X_tr.tolist())
    pad = lambda a: pad_sequences(tokenizer.texts_to_sequences(a.tolist()),
                                  maxlen=MAX_LENGTH, padding="post", truncating="post")
    vocab_size = min(MAX_WORDS, len(tokenizer.word_index) + 1)

    model = build_model(vocab_size, len(encoder.classes_))
    history = model.fit(
        pad(X_tr), y_tr, validation_data=(pad(X_va), y_va),
        epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0,
        callbacks=[EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
                   ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, min_lr=1e-5)])

    preds = np.argmax(model.predict(pad(X_te), verbose=0), axis=1)
    meta = {
        "accuracy": float(accuracy_score(y_te, preds)),
        "report": classification_report(y_te, preds, target_names=list(encoder.classes_),
                                        output_dict=True, zero_division=0),
        "cm": confusion_matrix(y_te, preds),
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
        "raw_rows": raw_rows, "cleaned_rows": cleaned_rows, "unique_rows": unique_rows,
        "n_train": len(X_tr), "n_val": len(X_va), "n_test": len(X_te),
        "vocab_size": vocab_size, "params": int(model.count_params()),
        "trained_at": datetime.now().strftime("%d %b %Y %H:%M"),
    }
    try:
        os.makedirs(MODEL_DIR, exist_ok=True)
        model.save(MODEL_PATH)
        pickle.dump(tokenizer, open(TOKENIZER_PATH, "wb"))
        pickle.dump(encoder, open(ENCODER_PATH, "wb"))
        pickle.dump(meta, open(META_PATH, "wb"))
    except Exception:
        pass  # saving is optional (e.g. read-only hosting)
    return model, tokenizer, encoder, meta


@st.cache_resource(show_spinner="Preparing the model. The first run trains it and can take a few minutes...")
def get_artifacts():
    paths = (MODEL_PATH, TOKENIZER_PATH, ENCODER_PATH, META_PATH)
    if all(os.path.exists(p) for p in paths):
        try:
            return (load_model(MODEL_PATH), pickle.load(open(TOKENIZER_PATH, "rb")),
                    pickle.load(open(ENCODER_PATH, "rb")), pickle.load(open(META_PATH, "rb")))
        except Exception:
            pass
    return train_model()


def predict_proba(texts):
    seqs = tokenizer.texts_to_sequences([clean_text(t) for t in texts])
    padded = pad_sequences(seqs, maxlen=MAX_LENGTH, padding="post", truncating="post")
    return model.predict(padded, verbose=0, batch_size=256)


def word_importance(text, target_idx):
    """Occlusion: how much does the predicted class probability drop when a word is removed?"""
    words = clean_text(text).split()[:MAX_LENGTH]
    if len(words) < 2:
        return []
    variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    base = predict_proba([" ".join(words)])[0][target_idx]
    probs = predict_proba(variants)[:, target_idx]
    return list(zip(words, (base - probs).tolist()))


def lexicon_compound(text):
    return None if _VADER is None else float(_VADER.polarity_scores(str(text))["compound"])


def final_decision(probs, text, classes, use_lexicon=True):
    """Combine the BiLSTM prediction with the lexicon cross-check.

    The BiLSTM is trained on a small template-style dataset, so it can be confidently wrong on
    unfamiliar wording. When the lexicon gives a strong signal that contradicts it, the lexicon wins
    and the result is flagged for review.
    """
    top = int(np.argmax(probs))
    model_label, model_conf = classes[top], float(probs[top])
    comp = lexicon_compound(text) if use_lexicon else None
    lex_label = None
    if comp is not None:
        lex_label = "positive" if comp >= LEX_STRONG else "negative" if comp <= -LEX_STRONG else None
    if lex_label is None:
        status = "model only" if comp is None else "no strong lexicon signal"
        final = model_label
    elif lex_label == model_label:
        status, final = "confirmed by lexicon", model_label
    else:
        status, final = "lexicon override", lex_label
    return {"model_label": model_label, "model_conf": model_conf, "compound": comp,
            "final": final, "status": status, "conflict": status == "lexicon override"}


def highlight_html(scores):
    top = max(abs(s) for _, s in scores) or 1e-9
    spans = []
    for w, s in scores:
        alpha = min(abs(s) / top, 1.0) * 0.75 if abs(s) > 0.005 else 0
        rgb = "34,197,94" if s > 0 else "239,68,68"
        spans.append(f'<span style="background:rgba({rgb},{alpha:.2f});padding:3px 8px;margin:2px;'
                     f'border-radius:6px;display:inline-block">{html.escape(w)}</span>')
    return "<div style='line-height:2.2'>" + " ".join(spans) + "</div>"


# ----------------------------------------------------------------- page
st.set_page_config(page_title="Customer Feedback Sentiment Analysis", page_icon="💬", layout="wide")
st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 2rem;}
.badge {display:inline-block; padding:8px 20px; border-radius:999px; color:white;
        font-weight:700; font-size:1.3rem; letter-spacing:.5px;}
div[data-testid="stMetric"] {background: rgba(128,128,128,.08); padding: 12px 16px; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)

df_clean, _ = load_clean_data()
if df_clean is None:
    st.error(f"Dataset `{CSV_NAME}` was not found. Place it in the `data/` folder of the repository.")
    st.stop()

model, tokenizer, encoder, meta = get_artifacts()
classes = list(encoder.classes_)

st.session_state.setdefault("history", [])
st.session_state.setdefault("fb_text", "")

# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("💬 Sentiment Analyzer")
    st.caption("BiLSTM + Attention · TensorFlow/Keras")
    threshold = st.slider("Minimum confidence", 50, 99, 70, help="Predictions below this are flagged as uncertain.") / 100
    explain = st.toggle("Explain predictions (word influence)", value=True)
    use_lex = st.toggle("Lexicon cross-check", value=_VADER is not None, disabled=_VADER is None,
                        help="Compares the BiLSTM with a general English sentiment lexicon and flags disagreements.")
    st.markdown("---")
    st.metric("Test accuracy", f"{meta['accuracy'] * 100:.2f}%")
    st.caption(f"Model parameters: {meta['params']:,}  \nVocabulary: {meta['vocab_size']:,} words  \nTrained: {meta['trained_at']}")
    if st.button("Clear prediction history", use_container_width=True):
        st.session_state["history"] = []
    st.markdown("---")
    st.caption("Mini project by **S. Rakshini**  \nMount Zion College of Engineering and Technology")

st.title("💬 Customer Feedback Sentiment Analysis")
st.caption("Classify customer feedback as Positive, Negative or Neutral with confidence scores and explanations.")

tab_single, tab_batch, tab_perf, tab_data, tab_about = st.tabs(
    ["🔍 Analyze feedback", "📂 Batch analysis", "📊 Model performance", "🗂️ Dataset explorer", "ℹ️ About"])

# ----------------------------------------------------------------- tab 1
with tab_single:
    def set_text(t):
        st.session_state["fb_text"] = t

    st.write("**Try an example or write your own:**")
    cols = st.columns(len(EXAMPLES))
    for col, (name, ex) in zip(cols, EXAMPLES.items()):
        col.button(name, on_click=set_text, args=(ex,), use_container_width=True)

    text = st.text_area("Customer feedback", key="fb_text", height=130,
                        placeholder="Type or paste customer feedback here...")

    if st.button("Analyze sentiment", type="primary"):
        if not text.strip() or len(clean_text(text)) < 3:
            st.warning("Please enter some feedback (letters and words) to analyze.")
        else:
            probs = predict_proba([text])[0]
            top = int(np.argmax(probs))
            dec = final_decision(probs, text, classes, use_lex)
            label, conf = dec["final"], dec["model_conf"]
            uncertain = (conf < threshold and not dec["conflict"]) and dec["status"] != "confirmed by lexicon"

            left, right = st.columns([1, 1])
            with left:
                shown = "UNCERTAIN" if uncertain else label.upper()
                color = "#f59e0b" if uncertain else COLORS.get(label, "#334155")
                st.markdown(f"<span class='badge' style='background:{color}'>"
                            f"{ICONS.get(label, '')} {shown}</span>", unsafe_allow_html=True)
                m1, m2 = st.columns(2)
                m1.metric(f"BiLSTM says {dec['model_label']}", f"{conf * 100:.1f}%")
                m2.metric("Lexicon score", "n/a" if dec["compound"] is None else f"{dec['compound']:+.2f}",
                          help="-1 = very negative, +1 = very positive (VADER lexicon).")
                if dec["conflict"]:
                    st.warning(f"The BiLSTM predicted **{dec['model_label']}**, but the sentiment lexicon found a "
                               f"strong **{label}** signal, so the lexicon result is shown. Please review manually.")
                elif uncertain:
                    st.warning(f"Confidence is below {threshold * 100:.0f}%. The closest label is "
                               f"**{label}**, but please review this feedback manually.")
                else:
                    st.caption(f"Decision: {dec['status']}.")
            with right:
                st.write("**Probability by class**")
                for c, p in sorted(zip(classes, probs), key=lambda t: -t[1]):
                    st.progress(float(p), text=f"{c.capitalize()}: {p * 100:.1f}%")

            if explain:
                scores = word_importance(text, top)
                if scores:
                    st.markdown("#### Which words influenced this result?")
                    st.markdown(highlight_html(scores), unsafe_allow_html=True)
                    st.caption(f"Green words push the model toward **{label}**; red words push it away. "
                               "Computed by removing each word and measuring the change in probability.")
                else:
                    st.caption("Word influence needs at least two words.")

            st.session_state["history"].append({
                "Time": datetime.now().strftime("%H:%M:%S"), "Feedback": text.strip(),
                "Sentiment": "uncertain" if uncertain else label, "BiLSTM confidence %": round(conf * 100, 2),
                "Lexicon score": None if dec["compound"] is None else round(dec["compound"], 2),
                "Decision": dec["status"]})

    if st.session_state["history"]:
        st.markdown("#### Prediction history (this session)")
        hist = pd.DataFrame(st.session_state["history"][::-1])
        st.dataframe(hist, use_container_width=True, hide_index=True)
        st.download_button("Download history (CSV)", hist.to_csv(index=False).encode("utf-8"),
                           "prediction_history.csv", "text/csv")

# ----------------------------------------------------------------- tab 2
with tab_batch:
    st.write("Upload a CSV with a column of feedback text, or paste several reviews (one per line).")
    mode = st.radio("Input method", ["Upload CSV", "Paste text"], horizontal=True)
    texts, source_df = [], None

    if mode == "Upload CSV":
        up = st.file_uploader("CSV file", type=["csv"])
        if up is not None:
            try:
                source_df = pd.read_csv(up)
                default = list(source_df.columns).index("feedback") if "feedback" in source_df.columns else 0
                col = st.selectbox("Column containing the feedback text", source_df.columns, index=default)
                source_df = source_df.dropna(subset=[col]).head(MAX_BATCH_ROWS).reset_index(drop=True)
                texts = source_df[col].astype(str).tolist()
                if len(source_df) == MAX_BATCH_ROWS:
                    st.info(f"Only the first {MAX_BATCH_ROWS:,} rows are analyzed.")
            except Exception as e:
                st.error(f"Could not read the file: {e}")
    else:
        pasted = st.text_area("One feedback per line", height=180)
        texts = [t.strip() for t in pasted.splitlines() if t.strip()][:MAX_BATCH_ROWS]
        source_df = pd.DataFrame({"feedback": texts}) if texts else None

    if texts and st.button("Analyze all", type="primary"):
        with st.spinner(f"Analyzing {len(texts):,} feedback entries..."):
            probs = predict_proba(texts)
        idx = probs.argmax(axis=1)
        decs = [final_decision(p, t, classes, use_lex) for p, t in zip(probs, texts)]
        out = source_df.copy()
        out["bilstm_prediction"] = [classes[i] for i in idx]
        out["bilstm_confidence_%"] = (probs.max(axis=1) * 100).round(2)
        out["lexicon_score"] = [None if d["compound"] is None else round(d["compound"], 2) for d in decs]
        out["predicted_sentiment"] = [d["final"] for d in decs]
        out["needs_review"] = [d["conflict"] or d["model_conf"] < threshold for d in decs]

        label_cols = [c for c in out.columns if c.lower() in ("sentiment", "label", "actual_sentiment")]
        if label_cols:
            actual = out[label_cols[0]].astype(str).str.strip().str.lower()
            a1 = float((out["bilstm_prediction"] == actual).mean() * 100)
            a2 = float((out["predicted_sentiment"] == actual).mean() * 100)
            e1, e2 = st.columns(2)
            e1.metric(f"Accuracy vs your '{label_cols[0]}' column: BiLSTM only", f"{a1:.1f}%")
            e2.metric("Accuracy with lexicon cross-check", f"{a2:.1f}%")

        counts = out["predicted_sentiment"].value_counts()
        m = st.columns(len(classes) + 1)
        m[0].metric("Total analyzed", f"{len(out):,}")
        for c, col in zip(classes, m[1:]):
            n = int(counts.get(c, 0))
            col.metric(f"{ICONS.get(c, '')} {c.capitalize()}", f"{n:,}", f"{n / len(out) * 100:.1f}%", delta_color="off")
        st.bar_chart(counts.reindex(classes).fillna(0))
        st.write(f"**{int(out['needs_review'].sum())}** entries are below the {threshold * 100:.0f}% confidence threshold.")
        st.dataframe(out, use_container_width=True, hide_index=True)
        st.download_button("Download results (CSV)", out.to_csv(index=False).encode("utf-8"),
                           "sentiment_results.csv", "text/csv")

# ----------------------------------------------------------------- tab 3
with tab_perf:
    rep = meta["report"]
    a, b, c, d = st.columns(4)
    a.metric("Test accuracy", f"{meta['accuracy'] * 100:.2f}%")
    b.metric("Macro precision", f"{rep['macro avg']['precision'] * 100:.2f}%")
    c.metric("Macro recall", f"{rep['macro avg']['recall'] * 100:.2f}%")
    d.metric("Macro F1-score", f"{rep['macro avg']['f1-score'] * 100:.2f}%")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Confusion matrix")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(meta["cm"], annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=classes, yticklabels=classes, ax=ax)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        fig.tight_layout()
        st.pyplot(fig)
    with c2:
        st.markdown("#### Per-class results")
        table = pd.DataFrame({k: rep[k] for k in classes}).T[["precision", "recall", "f1-score", "support"]]
        table[["precision", "recall", "f1-score"]] = (table[["precision", "recall", "f1-score"]] * 100).round(2)
        table["support"] = table["support"].astype(int)
        st.dataframe(table, use_container_width=True)
        st.markdown("#### Data used")
        st.write(f"- Rows in file: **{meta['raw_rows']:,}**  \n"
                 f"- After cleaning: **{meta['cleaned_rows']:,}**  \n"
                 f"- Unique feedback texts used: **{meta['unique_rows']:,}** "
                 f"({meta['cleaned_rows'] - meta['unique_rows']:,} exact duplicates removed)  \n"
                 f"- Train / validation / test: **{meta['n_train']:,} / {meta['n_val']:,} / {meta['n_test']:,}**")

    st.markdown("#### Training curves")
    h = meta["history"]
    g1, g2 = st.columns(2)
    g1.line_chart(pd.DataFrame({"Training": h["accuracy"], "Validation": h["val_accuracy"]}), y_label="Accuracy", x_label="Epoch")
    g2.line_chart(pd.DataFrame({"Training": h["loss"], "Validation": h["val_loss"]}), y_label="Loss", x_label="Epoch")
    st.info("Exact duplicate feedback is removed before the train/test split. The score above is measured on this "
            "dataset's own test split. The dataset is template-generated with a very small vocabulary, so a near-perfect "
            "score here does not mean perfect accuracy on real customer reviews. To measure real-world accuracy, upload "
            "your own labelled CSV (with a 'sentiment' column) in the Batch analysis tab.")

# ----------------------------------------------------------------- tab 4
with tab_data:
    dist = df_clean["sentiment"].value_counts()
    lens = df_clean["feedback"].str.split().str.len()
    m = st.columns(4)
    m[0].metric("Feedback entries", f"{len(df_clean):,}")
    m[1].metric("Unique texts", f"{df_clean['feedback'].nunique():,}")
    m[2].metric("Avg. words per entry", f"{lens.mean():.1f}")
    m[3].metric("Distinct words", f"{len({w for t in df_clean['feedback'] for w in t.split()}):,}",
                help="A very small vocabulary means the model has not seen most everyday words.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Class distribution")
        st.bar_chart(dist)
    with c2:
        st.markdown("#### Most common words")
        pick = st.selectbox("Sentiment", sorted(df_clean["sentiment"].unique()))
        words = Counter(w for t in df_clean.loc[df_clean["sentiment"] == pick, "feedback"]
                        for w in t.split() if w not in STOPWORDS and len(w) > 2)
        st.bar_chart(pd.Series(dict(words.most_common(12))))

    st.markdown("#### Browse the data")
    f1, f2 = st.columns([1, 2])
    flt = f1.selectbox("Filter by sentiment", ["all"] + sorted(df_clean["sentiment"].unique()))
    q = f2.text_input("Search feedback text")
    view = df_clean if flt == "all" else df_clean[df_clean["sentiment"] == flt]
    if q:
        view = view[view["feedback"].str.contains(q.lower(), regex=False)]
    st.caption(f"{len(view):,} matching rows (showing first 200)")
    st.dataframe(view.head(200), use_container_width=True, hide_index=True)

# ----------------------------------------------------------------- tab 5
with tab_about:
    st.markdown("""
### About this project
A deep learning NLP system that reads customer feedback and decides whether it is **positive, negative or neutral**,
and shows how confident it is.

**Pipeline:** text cleaning → tokenization → padding → embedding → bidirectional LSTM → attention → dense layers → softmax.

| Component | Detail |
|---|---|
| Framework | TensorFlow / Keras |
| Architecture | Bidirectional LSTM with Attention |
| Preprocessing | Lower-casing, URL / symbol removal, tokenization, padding to 80 tokens |
| Evaluation | Accuracy, precision, recall, F1-score, confusion matrix |
| Explainability | Word-level influence by occlusion |

**Decision logic:** the BiLSTM gives the primary prediction. A general English sentiment lexicon (VADER) acts as a
second opinion: if it finds a strong signal that contradicts the BiLSTM, the lexicon result is shown and flagged for review.

**Limitations:** the training dataset is template-generated and uses only a few hundred distinct words, so the
BiLSTM can be wrong on unfamiliar wording. No sentiment system is 100% accurate on real text; sarcasm, mixed opinions and
very short texts are hard. Use the confidence threshold and review flagged results manually. Training on a larger,
real-world labelled dataset is the main way to improve accuracy.

**Author:** S. Rakshini · B.Tech Artificial Intelligence and Data Science, Mount Zion College of Engineering and Technology
""")
