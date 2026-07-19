import json
import pickle
import re
import random

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# Download required NLTK resources
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("wordnet")


class RegistrationAssistant:

    def __init__(self):

        # NLP tools
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words("english"))

        # Load the trained ML model
        with open("intent_model.pkl", "rb") as file:
            self.model = pickle.load(file)

        # Load the TF-IDF vectorizer
        with open("vectorizer.pkl", "rb") as file:
            self.vectorizer = pickle.load(file)

        # Load intents
        with open("intents.json", "r", encoding="utf-8") as file:
            self.intents = json.load(file)

        # Store current user's registration information
        self.user_data = {}

        # Track conversation state
        self.current_step = None


    # -------------------------------
    # NLP PREPROCESSING
    # -------------------------------

    def preprocess_text(self, text):

        text = text.lower()

        text = re.sub(r"[^a-zA-Z\s]", "", text)

        tokens = nltk.word_tokenize(text)

        tokens = [
            self.lemmatizer.lemmatize(token)
            for token in tokens
            if token not in self.stop_words
        ]

        return " ".join(tokens)


    # -------------------------------
    # INTENT CLASSIFICATION
    # -------------------------------

    def classify_intent(self, text):

        processed_text = self.preprocess_text(text)

        text_vector = self.vectorizer.transform([processed_text])

        intent = self.model.predict(text_vector)[0]

        return intent


    # -------------------------------
    # ENTITY EXTRACTION
    # -------------------------------

    def extract_email(self, text):

        pattern = r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"

        match = re.search(pattern, text)

        if match:
            return match.group()

        return None


    def extract_name(self, text):

        patterns = [
            r"my name is ([a-zA-Z ]+)",
            r"i am ([a-zA-Z ]+)",
            r"i'm ([a-zA-Z ]+)"
        ]

        for pattern in patterns:

            match = re.search(
                pattern,
                text,
                re.IGNORECASE
            )

            if match:

                name = match.group(1).strip()

                return name.title()

        return None


    # -------------------------------
    # VALIDATION
    # -------------------------------

    def validate_email(self, email):

        pattern = r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"

        return re.match(pattern, email) is not None


    # -------------------------------
    # SAVE REGISTRATION
    # -------------------------------

    def save_registration(self):

        try:

            with open(
                "registrations.json",
                "r",
                encoding="utf-8"
            ) as file:

                registrations = json.load(file)

        except:

            registrations = []


        registrations.append(self.user_data)


        with open(
            "registrations.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                registrations,
                file,
                indent=4
            )


    # -------------------------------
    # CHAT RESPONSE
    # -------------------------------

    def get_response(self, user_input):

        # If chatbot is collecting a name
        if self.current_step == "name":

            name = self.extract_name(user_input)

            if not name:

                name = user_input.strip().title()

            self.user_data["name"] = name

            self.current_step = "email"

            return (
                f"Nice to meet you, {name}! 😊\n"
                "Please enter your email address."
            )


        # If chatbot is collecting an email
        if self.current_step == "email":

            email = self.extract_email(user_input)

            if not email:

                return (
                    "Please enter a valid email address.\n"
                    "Example: student@gmail.com"
                )

            if not self.validate_email(email):

                return "The email format is invalid. Please try again."

            self.user_data["email"] = email

            self.current_step = "field"

            return "Great! What is your field of study?"


        # If chatbot is collecting field
        if self.current_step == "field":

            self.user_data["field"] = user_input.strip()

            self.current_step = "experience"

            return (
                "Thank you! 😊\n"
                "What is your programming experience level?\n"
                "Example: Beginner, Intermediate, or Advanced"
            )


        # If chatbot is collecting experience
        if self.current_step == "experience":

            self.user_data["experience"] = user_input.strip()

            self.user_data["registration_status"] = "Completed"

            self.save_registration()

            self.current_step = None

            return (
                "🎉 Registration completed successfully!\n\n"
                f"Name: {self.user_data['name']}\n"
                f"Email: {self.user_data['email']}\n"
                f"Field: {self.user_data['field']}\n"
                f"Experience: {self.user_data['experience']}"
            )


        # Classify user intent
        intent = self.classify_intent(user_input)


        # Start registration
        if intent == "registration":

            self.user_data = {}

            self.current_step = "name"

            return (
                "Great! 🎓 I will help you register for the internship.\n"
                "Please enter your full name."
            )


        # Find response for intent
        for item in self.intents["intents"]:

            if item["tag"] == intent:

                return random.choice(item["responses"])


        # Fallback response
        return (
            "I'm sorry, I didn't understand that. "
            "Could you please rephrase your question?"
        )