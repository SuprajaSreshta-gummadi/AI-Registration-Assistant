from flask import Flask, render_template, request, jsonify

from chatbot import RegistrationAssistant


# Create Flask application
app = Flask(__name__)


# Create chatbot object
assistant = RegistrationAssistant()


# Home page
@app.route("/")
def home():

    return render_template("index.html")


# Chat endpoint
@app.route("/chat", methods=["POST"])
def chat():

    data = request.get_json()

    user_message = data.get("message", "")


    if not user_message:

        return jsonify({
            "response": "Please enter a message."
        })


    bot_response = assistant.get_response(user_message)


    return jsonify({
        "response": bot_response
    })


# Start Flask application
if __name__ == "__main__":

    app.run(
        debug=True
    )