# COVID-19 Tweet Sentiment Analysis

## Project Overview

This project focuses on analyzing the sentiment of tweets related to COVID-19 using Natural Language Processing (NLP) and Deep Learning.

The goal is to classify each tweet into one of three sentiment categories:
- **Negative**
- **Neutral**
- **Positive**

We implemented and compared different deep learning models to see how well they perform on this task. We also developed a Streamlit application where users can enter a tweet and get its predicted sentiment.

## Dataset

The project uses the **COVID-19 NLP Text Classification** dataset.

The dataset contains tweets discussing COVID-19 and originally includes five sentiment labels:
- Extremely Negative
- Negative
- Neutral
- Positive
- Extremely Positive

To simplify the classification task, we combined the labels into three classes:

| Original Labels | Final Label |
|---|---|
| Extremely Negative, Negative | Negative |
| Neutral | Neutral |
| Positive, Extremely Positive | Positive |

## Data Preprocessing

Before training the models, we cleaned the tweet text to reduce unnecessary noise and make it easier for the models to learn from the data.

The preprocessing steps included:

- Converting text to lowercase.
- Removing URLs, HTML tags, mentions, and emojis.
- Expanding contractions.
- Removing numbers and punctuation.
- Removing the hashtag symbol while keeping the actual hashtag word.
- Tokenizing the text.
- Removing stopwords while keeping negation words such as *not*, *no*, and *never*.
- Applying lemmatization.

For the transformer model, we used the original tweet text with its own tokenizer instead of applying the full preprocessing pipeline.

## Models

We implemented and evaluated three deep learning approaches:

### 1. Simple RNN

A Simple Recurrent Neural Network was used as a baseline model. It processes text sequentially and learns patterns between words, but it can struggle with remembering information from earlier parts of longer sentences.

### 2. LSTM

Long Short-Term Memory (LSTM) is an improved type of recurrent neural network. It uses memory cells and gates to keep important information and reduce the problems that regular RNNs face when dealing with longer sequences.

### 3. TinyBERT

TinyBERT is a smaller and lighter version of the BERT architecture. It uses attention mechanisms to understand the context of words in a sentence.

We initially attempted to fine-tune DistilBERT, but the Kaggle GPU kernel kept crashing during training. We switched to TinyBERT because it is more lightweight and requires fewer computational resources. We also adjusted some training settings, including the maximum sequence length, to make training more manageable.

## Model Evaluation

The models were evaluated using the same test set to make the comparison fair.

The evaluation metrics included:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The models were evaluated using accuracy, precision, recall, F1-score, and confusion matrices. These metrics helped us compare their performance and understand where each model made mistakes.

The detailed evaluation results and confusion matrices are available in the project notebook.

## Streamlit Application

We also built a simple Streamlit application that allows users to test the trained models.

The application allows users to:
- Enter a tweet or any text.
- Choose between LSTM and TinyBERT.
- Get the predicted sentiment.
- View the prediction confidence.
- View the probability assigned to each sentiment class.

The application uses a separate preprocessing and tokenization pipeline for each model to make sure the input is handled in the same way it was during training.

## How to Run the Project

### 1. Clone the repository

```bash
git clone <repository-link>
cd <project-folder>
```

### 2. Create and activate a virtual environment

For Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install the required libraries (this might take some time)

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

Make sure the saved model files are available in the `saved_models` folder before running the application.

## Conclusion

In this project, we explored different deep learning approaches for classifying the sentiment of COVID-19 tweets.

The three models gave us a chance to compare how different architectures deal with text. Simple RNN provides a basic starting point, while LSTM improves on it by being able to remember information over longer sequences. TinyBERT takes a different approach by using attention to understand the context and relationships between words.

## Conclusion

In this project, we explored different deep learning approaches for classifying the sentiment of COVID-19 tweets.

We implemented Simple RNN and LSTM models and also experimented with TinyBERT. Comparing these models helped us understand the differences between traditional recurrent networks and transformer-based models.

Simple RNN provides a basic starting point, while LSTM improves its ability to remember information from earlier parts of a sentence. TinyBERT uses attention mechanisms to understand the context and relationships between words.

Overall, this project gave us practical experience with NLP, text preprocessing, model training, evaluation, and deploying trained models through a Streamlit application.

One important thing we noticed is that model performance is not only about the architecture itself. The way text is preprocessed, tokenized, and passed to the model also matters.

Overall, this project helped us understand how NLP models can be used for sentiment analysis and gave us practical experience with data preprocessing, model training, evaluation, and deploying models through a simple application.