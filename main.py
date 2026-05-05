"""
====================================================
Korean Proverb LSTM - Mr.pang's First Language Model
====================================================
Author: Mr.pang (12 years old, South Korea)
Date: 2026

A simple LSTM model that predicts the next word in 
Korean proverbs (속담). Trained on 50 Korean proverbs.

This is my first language model - the same principle 
behind ChatGPT, just much smaller!
"""

import tensorflow as tf
from tensorflow import keras
import numpy as np


# ====================================================
# 1. Korean Proverbs Dataset (50 sayings)
# ====================================================

sayings = [
    "가는 말이 고와야 오는 말이 곱다",
    "백지장도 맞들면 낫다",
    "우물 안 개구리",
    "호랑이도 제 말 하면 온다",
    "천 리 길도 한 걸음부터",
    "낮말은 새가 듣고 밤말은 쥐가 듣는다",
    "가재는 게 편이다",
    "등잔 밑이 어둡다",
    "콩 심은 데 콩 나고 팥 심은 데 팥 난다",
    "고래 싸움에 새우 등 터진다",
    "원숭이도 나무에서 떨어진다",
    "꿩 대신 닭",
    "소 잃고 외양간 고친다",
    "말 한마디에 천 냥 빚을 갚는다",
    "쥐구멍에도 볕 들 날 있다",
    "병 주고 약 준다",
    "사공이 많으면 배가 산으로 간다",
    "도토리 키 재기",
    "윗물이 맑아야 아랫물이 맑다",
    "자라 보고 놀란 가슴 솥뚜껑 보고 놀란다",
    "구슬이 서 말이라도 꿰어야 보배",
    "발 없는 말이 천 리 간다",
    "벼는 익을수록 고개를 숙인다",
    "수박 겉 핥기",
    "낫 놓고 기역 자도 모른다",
    "뛰는 놈 위에 나는 놈 있다",
    "티끌 모아 태산",
    "급할수록 돌아가라",
    "남의 떡이 더 커 보인다",
    "맥수지탄이라",
    "가뭄에 콩 나듯",
    "개구리 올챙이 적 생각 못한다",
    "달면 삼키고 쓰면 뱉는다",
    "물에 빠진 사람 지푸라기라도 잡는다",
    "배보다 배꼽이 더 크다",
    "산 입에 거미줄 치랴",
    "세 살 버릇 여든까지 간다",
    "아니 땐 굴뚝에 연기 날까",
    "엎친 데 덮친 격",
    "오르지 못할 나무는 쳐다보지도 마라",
    "옷이 날개라",
    "이 없으면 잇몸으로 산다",
    "지렁이도 밟으면 꿈틀한다",
    "친구 따라 강남 간다",
    "콩 볶아 먹다가 가마솥 깨뜨린다",
    "팔이 안으로 굽는다",
    "하늘이 무너져도 솟아날 구멍이 있다",
    "한 술 밥에 배부르랴",
    "호미로 막을 것을 가래로 막는다",
    "꿩 먹고 알 먹고"
]

print(f"📚 Total proverbs: {len(sayings)}")


# ====================================================
# 2. Tokenization (Split into words)
# ====================================================

# Combine all proverbs into one text
all_text = " ".join(sayings)
words = all_text.split()

print(f"📝 Total words: {len(words)}")


# ====================================================
# 3. Build Vocabulary (Word ↔ Index dictionaries)
# ====================================================

unique_words = sorted(set(words))
word_to_idx = {word: i for i, word in enumerate(unique_words)}
idx_to_word = {i: word for i, word in enumerate(unique_words)}

vocab_size = len(unique_words)
print(f"📖 Vocabulary size: {vocab_size}")


# ====================================================
# 4. Convert Words to Numbers
# ====================================================

sequences = [word_to_idx[word] for word in words]


# ====================================================
# 5. Create Training Data (Sliding Window)
# ====================================================

window_size = 4  # Use 4 words to predict the 5th

X = []
y = []

for i in range(len(sequences) - window_size):
    X.append(sequences[i:i+window_size])
    y.append(sequences[i+window_size])

X = np.array(X)
y = np.array(y)

print(f"🎯 Training samples: {X.shape[0]}")


# ====================================================
# 6. Build LSTM Model
# ====================================================

model = keras.Sequential([
    keras.layers.Embedding(vocab_size, 16, input_length=window_size),
    keras.layers.LSTM(64),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(vocab_size, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\n🧠 Model Architecture:")
model.summary()


# ====================================================
# 7. Train the Model
# ====================================================

print("\n🚀 Training started...")
history = model.fit(
    X, y,
    epochs=200,
    verbose=1
)

final_acc = history.history['accuracy'][-1]
print(f"\n✅ Final accuracy: {final_acc*100:.2f}%")


# ====================================================
# 8. Prediction Function
# ====================================================

def predict_next_word(seed_words):
    """
    Predict the next word based on 4 input words.
    
    Args:
        seed_words: List of 4 Korean words
    
    Returns:
        Next predicted word (string) or None if not in vocab
    """
    seed_idx = []
    for word in seed_words:
        if word in word_to_idx:
            seed_idx.append(word_to_idx[word])
        else:
            print(f"❌ '{word}' not in vocabulary")
            return None
    
    seed_array = np.array([seed_idx])
    prediction = model.predict(seed_array, verbose=0)
    predicted_idx = np.argmax(prediction[0])
    predicted_word = idx_to_word[predicted_idx]
    
    return predicted_word


# ====================================================
# 9. Test with Known Proverbs
# ====================================================

test_cases = [
    ["가는", "말이", "고와야", "오는"],
    ["천", "리", "길도", "한"],
    ["호랑이도", "제", "말", "하면"],
]

print("\n=== Test Predictions ===")
for words in test_cases:
    next_word = predict_next_word(words)
    print(f"{' '.join(words)} → {next_word}")


# ====================================================
# 10. Interactive Mode
# ====================================================

def interactive_predict():
    """
    Interactive mode: User inputs 4 words, 
    model predicts the next word.
    """
    print("\n=== Korean Proverb Prediction Game ===")
    print("Enter 4 words → Get the predicted next word!")
    print("Type 'quit' to exit\n")
    
    while True:
        user_input = input("Enter 4 words (space-separated): ")
        
        if user_input.lower() == 'quit':
            print("Goodbye! 👋")
            break
        
        words = user_input.split()
        
        if len(words) != 4:
            print(f"⚠️ Need exactly 4 words, got {len(words)}\n")
            continue
        
        next_word = predict_next_word(words)
        
        if next_word:
            print(f"→ Next word: {next_word}\n")


# Run interactive mode
if __name__ == "__main__":
    interactive_predict()
