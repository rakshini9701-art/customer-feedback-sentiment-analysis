# Customer Feedback Sentiment Analysis (BiLSTM + Attention)

A deep learning NLP mini-project that classifies customer feedback as **Positive**, **Negative** or **Neutral**, and reports a confidence percentage for new feedback.

## Architecture

```
Customer Feedback → Cleaning → Tokenization → Padding → Embedding
→ Bidirectional LSTM → Attention → Dense + Dropout → Softmax (Positive / Negative / Neutral)
```

## Tech Stack

Python, TensorFlow/Keras, NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn

## Project Structure

```
.
├── sentiment_analysis.py   # training, evaluation and prediction
├── data/
│   └── customer_feedback_diverse.csv   # columns: feedback, sentiment
├── model/                  # created automatically after training
├── requirements.txt
└── README.md
```

## How to Run

```bash
git clone https://github.com/rakshini9701-art/customer-feedback-sentiment-analysis.git
cd customer-feedback-sentiment-analysis
pip install -r requirements.txt
python sentiment_analysis.py
```

The script trains the model, shows the confusion matrix and accuracy/loss curves, saves the model, then lets you type new feedback to predict its sentiment.

## Sample Output

```
Enter new customer feedback: The battery drains very quickly and I am disappointed with the product.
Predicted Sentiment: NEGATIVE
Confidence: 90.83 %
```

## Future Scope

- Larger real-world datasets
- Multi-language support
- Identify specific customer problems
- Web dashboard and real-time feedback analysis

## Author

S. Rakshini – B.Tech Artificial Intelligence and Data Science, Mount Zion College of Engineering and Technology
