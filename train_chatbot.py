import json
import os
import pickle
import random

import nltk
import numpy as np
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import SGD


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INTENTS_PATH = os.path.join(BASE_DIR, "intents.json")
WORDS_PATH = os.path.join(BASE_DIR, "words.pkl")
CLASSES_PATH = os.path.join(BASE_DIR, "classes.pkl")
MODEL_PATH = os.path.join(BASE_DIR, "chatbot_model.h5")

IGNORE_LETTERS = {"?", "!", ".", ",", ";", ":", "-", "'", "\"", "(", ")"}
lemmatizer = WordNetLemmatizer()


def ensure_nltk_data():
    """Download the small NLTK files needed for lemmatization if missing."""
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet")

    try:
        nltk.data.find("corpora/omw-1.4")
    except LookupError:
        nltk.download("omw-1.4")


def load_intents():
    """Load Philippine History intents from intents.json."""
    with open(INTENTS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def tokenize_and_lemmatize(sentence):
    """Split a pattern into words and reduce each word to its base form."""
    tokens = nltk.wordpunct_tokenize(sentence)
    return [
        lemmatizer.lemmatize(token.lower())
        for token in tokens
        if token not in IGNORE_LETTERS
    ]


def build_training_data(intents):
    """Create vocabulary, intent classes, and pattern documents from intents.json."""
    words = []
    classes = []
    documents = []

    for intent in intents["intents"]:
        tag = intent["tag"]
        patterns = intent.get("patterns", [])

        # Fallback has no patterns, so it is handled by confidence threshold in app.py.
        if not patterns:
            continue

        if tag not in classes:
            classes.append(tag)

        for pattern in patterns:
            word_list = tokenize_and_lemmatize(pattern)
            words.extend(word_list)
            documents.append((word_list, tag))

    words = sorted(set(words))
    classes = sorted(set(classes))

    return words, classes, documents


def create_training_arrays(words, classes, documents):
    """Convert tokenized patterns into bag-of-words rows and one-hot class labels."""
    training = []
    empty_output = [0] * len(classes)

    for document_words, document_tag in documents:
        bag = []
        word_set = set(document_words)

        for word in words:
            bag.append(1 if word in word_set else 0)

        output_row = empty_output[:]
        output_row[classes.index(document_tag)] = 1
        training.append([bag, output_row])

    random.shuffle(training)
    training = np.array(training, dtype=object)

    train_x = np.array(list(training[:, 0]))
    train_y = np.array(list(training[:, 1]))

    return train_x, train_y


def build_model(input_size, output_size):
    """Build a small beginner-friendly ANN for intent classification."""
    model = Sequential()
    model.add(Dense(128, input_shape=(input_size,), activation="relu"))
    model.add(Dropout(0.5))
    model.add(Dense(64, activation="relu"))
    model.add(Dropout(0.5))
    model.add(Dense(output_size, activation="softmax"))

    optimizer = SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
    model.compile(loss="categorical_crossentropy", optimizer=optimizer, metrics=["accuracy"])

    return model


def main():
    ensure_nltk_data()
    intents = load_intents()
    words, classes, documents = build_training_data(intents)
    train_x, train_y = create_training_arrays(words, classes, documents)

    with open(WORDS_PATH, "wb") as file:
        pickle.dump(words, file)

    with open(CLASSES_PATH, "wb") as file:
        pickle.dump(classes, file)

    model = build_model(len(train_x[0]), len(train_y[0]))
    model.fit(train_x, train_y, epochs=250, batch_size=8, verbose=1)
    model.save(MODEL_PATH)

    history_topics = [intent["topic"] for intent in intents["intents"] if intent.get("topic")]
    print("\nTraining complete.")
    print(f"Generated: {os.path.basename(WORDS_PATH)}")
    print(f"Generated: {os.path.basename(CLASSES_PATH)}")
    print(f"Generated: {os.path.basename(MODEL_PATH)}")
    print(f"Philippine History topics: {len(history_topics)}")
    print(f"Intent classes: {len(classes)}")
    print(f"Training patterns: {len(documents)}")


if __name__ == "__main__":
    main()
