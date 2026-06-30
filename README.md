# Philippine History ANN Chatbot

This is a beginner-friendly Flask chatbot for Philippine History. It uses `intents.json` as the dataset, trains a small Artificial Neural Network with TensorFlow/Keras, and serves the chatbot in a web page.

The dataset keeps **45 Philippine History topics**.

## Files

```text
philippine_history_chatbot_vscode/
|-- app.py
|-- train_chatbot.py
|-- intents.json
|-- check_dataset.py
|-- requirements.txt
|-- run_windows.bat
|-- templates/
|   `-- index.html
`-- static/
    `-- style.css
```

## Install Requirements

TensorFlow must run on a supported Python version. On this computer, use Python 3.12:

```bash
py -3.12 -m pip install -r requirements.txt
```

## Train The Chatbot

Run:

```bash
py -3.12 train_chatbot.py
```

Training reads patterns and responses from `intents.json`. It creates these generated files:

```text
words.pkl
classes.pkl
chatbot_model.h5
```

## Run The Chatbot

After training, run:

```bash
py -3.12 app.py
```

Open this in a browser:

```text
http://127.0.0.1:5000
```

## Fast Way On Windows

Double-click:

```text
run_windows.bat
```

It installs requirements, trains the model if `chatbot_model.h5` is missing, then starts Flask.

## Check Topic Count

```bash
py -3.12 check_dataset.py
```

## Sample Questions

- Who is Jose Rizal?
- Who is Lapu-Lapu?
- What is the Katipunan?
- What happened in the Cry of Pugad Lawin?
- What is the Treaty of Paris?
- What happened in EDSA People Power?
- Show topics
