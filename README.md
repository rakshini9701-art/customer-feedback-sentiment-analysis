# 💬 Customer Feedback Sentiment Analysis

A deep learning NLP application that classifies customer feedback as **Positive**, **Negative** or **Neutral**, shows its confidence, and explains which words drove the result.

**Live demo:** https://customer-feedback-sentiment-analysis-hyrcvg4krmwczi3yjzg9ki.streamlit.app

![Python](https://img.shields.io/badge/Python-3.x-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange) ![Streamlit](https://img.shields.io/badge/App-Streamlit-red)

## Features

- **Single analysis:** sentiment label, BiLSTM confidence, lexicon score and probability by class
- **Word-level explanation:** highlights words that pushed the prediction towards or away from the result
- **Lexicon cross-check:** a general English sentiment lexicon (VADER) acts as a second opinion; strong disagreements are flagged for review
- **Batch analysis:** upload a CSV or paste many reviews, then download the results; if the file has a `sentiment` column the app reports accuracy against it
- **Model performance dashboard:** accuracy, precision, recall, F1-score, confusion matrix, training curves
- **Dataset explorer:** class balance, common words per sentiment, searchable data
- **Adjustable confidence threshold** for flagging uncertain predictions

## Architecture

```
Feedback → Cleaning → Tokenization → Padding → Embedding
→ Bidirectional LSTM → Attention → Dense + Dropout → Softmax
                                                      ↓
                                  Lexicon (VADER) cross-check → Final decision
```

## Tech Stack

Python · TensorFlow/Keras · Scikit-learn · Pandas · NumPy · Matplotlib · Seaborn · Streamlit · VADER

## Project Structure

```
.
├── app.py                  # Streamlit web application
├── sentiment_analysis.py   # standalone training / evaluation script
├── data/
│   └── customer_feedback_diverse.csv
├── .streamlit/config.toml  # app theme
├── requirements.txt
└── README.md
```

## Run Locally

```bash
git clone https://github.com/rakshini9701-art/customer-feedback-sentiment-analysis.git
cd customer-feedback-sentiment-analysis
pip install -r requirements.txt
streamlit run app.py
```

The first launch trains the model from the dataset (a few minutes) and caches it.

## Results and Limitations

On this project's dataset the BiLSTM reaches very high test accuracy, but that number should be read with care:

- The dataset is **template-generated** and uses only about 190 distinct words. Many common words (for example "disappointed", "love", "terrible") never appear in it.
- Exact duplicate texts are removed before the train/test split, but near-identical template sentences remain, so the test score is optimistic.
- On real-world wording the BiLSTM alone can be wrong, which is why the app adds a lexicon cross-check and a confidence threshold.
- No sentiment classifier is 100% accurate on real text. Sarcasm, mixed opinions and very short texts are hard.

**Future work:** train on a larger real-world labelled dataset, use pretrained language models, support multiple languages, and add aspect-level analysis (battery, delivery, price).

## Author

**S. Rakshini** · B.Tech Artificial Intelligence and Data Science, Mount Zion College of Engineering and Technology
