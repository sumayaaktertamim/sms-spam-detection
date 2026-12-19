
import os
import streamlit as st
import pickle
import string
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Get the project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load trained model
with open(os.path.join(BASE_DIR, "spam_model.pkl"), "rb") as file:
    model = pickle.load(file)

# Load TF-IDF vectorizer
with open(os.path.join(BASE_DIR, "tfidf_vectorizer.pkl"), "rb") as file:
    tfidf = pickle.load(file)

# Website title
st.title("SMS Spam Detector")

st.write("Check whether your SMS message is Spam or Normal.")

# Message input
message = st.text_area("Enter your SMS message:")

# Prediction button
if st.button("Predict"):

    if message.strip() == "":
        st.warning("Please enter a message.")

    else:
        # Convert message to lowercase
        clean_message = message.lower()

        # Remove punctuation
        clean_message = clean_message.translate(
            str.maketrans("", "", string.punctuation)
        )

        # Remove stopwords
        clean_message = " ".join(
            word for word in clean_message.split()
            if word not in ENGLISH_STOP_WORDS
        )

        # Show cleaned message
        st.write("Cleaned Message:", clean_message)

        # Convert message into TF-IDF vector
        message_vector = tfidf.transform([clean_message])

        # Predict message category
        prediction = model.predict(message_vector)

        # Display result
        if prediction[0] == 1:
            st.error("Spam Message")
        else:
            st.success("Ham Message")
