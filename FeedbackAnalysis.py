import nltk


import pandas as pd
import re

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# 📥 Download necessary NLTK data
nltk.download('stopwords')
nltk.download('wordnet')

def preprocess_text(text):
    """
    Cleans and preprocesses input text by removing
    special characters, lowercasing, removing stopwords,
    and lemmatizing each token.
    """
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))

    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower()

    # Tokenize and remove stop words
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]

    return ' '.join(tokens)



data = {
    'Text': [
        "The product is great and works perfectly!",
        "Terrible experience, I want a refund.",
        "The service was okay, not too bad.",
        "Excellent quality, very satisfied.",
        "Horrible support, very disappointed.",
        "Average product, not what I expected.",
        "Amazing customer service and quick delivery.",
        "The item broke after one use.",
        "Good quality for the price.",
        "Worst purchase ever!"
    ],
    'Sentiment': [
        'positive', 'negative', 'neutral', 'positive', 'negative',
        'neutral', 'positive', 'negative', 'positive', 'negative'
    ]
}

df = pd.DataFrame(data)

# Apply preprocessing
df['Cleaned_Text'] = df['Text'].apply(preprocess_text)

X = df['Cleaned_Text']
y = df['Sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

svm = SVC(kernel='linear', random_state=42)
svm.fit(X_train_tfidf, y_train)


y_pred = svm.predict(X_test_tfidf)

print("\n📈 Model Performance Report:")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


joblib.dump(svm, "svm_sentiment_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
print("\n✅ Model and vectorizer saved successfully!\n")

def predict_sentiment(user_input):
    """
    Predicts sentiment for a given user input string.
    """
    model = joblib.load("svm_sentiment_model.pkl")
    tfidf = joblib.load("tfidf_vectorizer.pkl")

    cleaned = preprocess_text(user_input)
    features = tfidf.transform([cleaned])
    prediction = model.predict(features)[0]

    return prediction


if __name__ == "__main__":
    print(" Sentiment Analysis System Ready!")
    print("Type your review or 'exit' to quit.\n")

    while True:
        text = input("Enter text: ")
        if text.lower() == "exit":
            print("Exiting... Have a nice day!")
            break
        sentiment = predict_sentiment(text)
        print(f"Predicted Sentiment ➜ {sentiment}\n")
