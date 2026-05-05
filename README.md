# Korean Proverb LSTM 🎯

My first language model! An LSTM that predicts 
the next word in Korean proverbs (속담).

## 🧠 What I Built

This is the same principle behind ChatGPT — 
just a tiny version trained on 50 Korean proverbs.

- **Training data**: 50 Korean proverbs (216 words)
- **Vocabulary**: 191 unique words
- **Model**: Embedding (16d) → LSTM (64) → Dense → Softmax
- **Final accuracy**: 100% on training data

## 🎮 How to Use

```bash
python proverb_lstm.py
```

Then enter 4 Korean words:
