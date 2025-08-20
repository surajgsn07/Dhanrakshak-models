from flask import Flask, request, jsonify
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from waitress import serve

# Load the dataset
df = pickle.load(open("spam_df.pkl", "rb"))

# Vectorize the text
tfidf = TfidfVectorizer(max_features=3000)
X = tfidf.fit_transform(df['tranformed_content']).toarray()
Y = df["target"].values

# Split and train the model
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=2)
mnb = MultinomialNB()
mnb.fit(X_train, y_train)

# Initialize Flask app
app = Flask(__name__)

# Function to check for spam
def checkSpam(text):
    if not text:
        return None
    try:
        new_text = [text]
        X_new = tfidf.transform(new_text).toarray()
        y_pred = mnb.predict(X_new)
        return bool(y_pred[0])
    except Exception:
        return None

# API endpoint to check spam
@app.route("/check-spam", methods=["POST"])
def check():
    try:
        data = request.get_json()
        text = data.get("text")

        if not text:
            return jsonify({"error": "Please provide a text"}), 400

        is_spam = checkSpam(text)
        if is_spam is None:
            return jsonify({"error": "Unable to process text"}), 500

        return jsonify({"isSpam": is_spam}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Run the app
if __name__ == "__main__":
    print("Logiing...")
    serve(app, host="0.0.0.0", port=8080)
