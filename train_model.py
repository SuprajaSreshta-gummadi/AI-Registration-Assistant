import json
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


# Load the intent training data
with open("intents.json", "r", encoding="utf-8") as file:
    data = json.load(file)


# Store training sentences and their intent labels
training_sentences = []
training_labels = []


for intent in data["intents"]:

    tag = intent["tag"]

    for pattern in intent["patterns"]:

        training_sentences.append(pattern)
        training_labels.append(tag)


# Convert text into numerical features
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english"
)


X = vectorizer.fit_transform(training_sentences)


# Train the Machine Learning model
model = LogisticRegression(
    max_iter=1000
)


model.fit(X, training_labels)


# Save the trained model
with open("intent_model.pkl", "wb") as file:
    pickle.dump(model, file)


# Save the vectorizer
with open("vectorizer.pkl", "wb") as file:
    pickle.dump(vectorizer, file)


print("✅ Intent classification model trained successfully!")
print("✅ Model saved as intent_model.pkl")
print("✅ Vectorizer saved as vectorizer.pkl")