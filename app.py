import streamlit as st
import numpy as np
import tensorflow as tf
import torch
import pickle
import json
import re
import emoji
import contractions
import nltk

from nltk import word_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer

from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# Download required NLTK resources
for resource in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(resource, quiet=True)


# Initialize preprocessing resources
lemmatizer = WordNetLemmatizer()

# Preserve negation words
stop_words = set(stopwords.words("english")) - {"not", "no", "nor", "never"}


# LSTM preprocessing
def preprocess(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"@\w+", "", text)
    text = emoji.replace_emoji(text, replace="")
    text = contractions.fix(text)
    text = text.replace('#', "")
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = word_tokenize(text)
    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word not in stop_words
    ]

    return " ".join(tokens)


# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Load saved models and supporting files
@st.cache_resource
def load_models():

    lstm_model = tf.keras.models.load_model(
        "saved_models/lstm_model.keras"
    )

    with open("saved_models/keras_tokenizer.pkl", "rb") as file:
        keras_tokenizer = pickle.load(file)

    with open("saved_models/label_encoder.pkl", "rb") as file:
        label_encoder = pickle.load(file)

    with open("saved_models/sequence_config.json", "r") as file:
        sequence_config = json.load(file)

    max_len = sequence_config["max_len"]

    tinybert_path = "saved_models/tinybert_sentiment_model"

    bert_tokenizer = AutoTokenizer.from_pretrained(tinybert_path)

    bert_model = AutoModelForSequenceClassification.from_pretrained(
        tinybert_path
    )

    bert_model.to(device)
    bert_model.eval()

    return (
        lstm_model,
        keras_tokenizer,
        label_encoder,
        max_len,
        bert_tokenizer,
        bert_model
    )


# Load models
try:
    (
        lstm_model,
        keras_tokenizer,
        label_encoder,
        max_len,
        bert_tokenizer,
        bert_model
    ) = load_models()

except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()


# Application interface
st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="💬",
    layout="centered"
)

st.title("💬 Sentiment Analysis")
st.write(
    "Analyze the sentiment of a tweet using LSTM or TinyBERT."
)

model_choice = st.selectbox(
    "Choose a model:",
    ["LSTM", "TinyBERT"]
)

user_text = st.text_area(
    "Enter a tweet or text:",
    placeholder="Type your text here...",
    height=150
)


# Prediction
if st.button("Predict Sentiment", type="primary"):

    if not user_text.strip():
        st.warning("Please enter some text first.")

    else:

        with st.spinner("Analyzing sentiment..."):

            if model_choice == "LSTM":

                cleaned_text = preprocess(user_text)

                sequence = keras_tokenizer.texts_to_sequences(
                    [cleaned_text]
                )

                padded_sequence = pad_sequences(
                    sequence,
                    maxlen=max_len,
                    padding="post",
                    truncating="post"
                )

                probabilities = lstm_model.predict(
                    padded_sequence,
                    verbose=0
                )[0]

            else:

                inputs = bert_tokenizer(
                    user_text,
                    return_tensors="pt",
                    truncation=True,
                    padding=True,
                    max_length=96
                )

                inputs = {
                    key: value.to(device)
                    for key, value in inputs.items()
                }

                with torch.no_grad():
                    outputs = bert_model(**inputs)

                probabilities = torch.softmax(
                    outputs.logits,
                    dim=1
                ).cpu().numpy()[0]


        predicted_index = int(np.argmax(probabilities))

        predicted_sentiment = label_encoder.inverse_transform(
            [predicted_index]
        )[0]

        confidence = float(probabilities[predicted_index])


        # Display prediction
        st.subheader("Prediction Result")

        st.success(f"Predicted Sentiment: {predicted_sentiment}")

        st.metric(
            label="Confidence",
            value=f"{confidence * 100:.2f}%"
        )

        # Display class probabilities
        st.subheader("Class Probabilities")

        for index, label in enumerate(label_encoder.classes_):

            probability = float(probabilities[index])

            st.write(f"**{label}: {probability * 100:.2f}%**")

            st.progress(probability)
