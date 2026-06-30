import json
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INTENTS_PATH = os.path.join(BASE_DIR, "intents.json")

with open(INTENTS_PATH, "r", encoding="utf-8") as file:
    data = json.load(file)

history_topics = [intent["topic"] for intent in data["intents"] if intent.get("topic")]
patterns = sum(len(intent.get("patterns", [])) for intent in data["intents"])

print("Philippine History Chatbot dataset check")
print(f"History topics: {len(history_topics)}")
print(f"Total patterns/questions: {patterns}")

if 30 <= len(history_topics) <= 50:
    print("OK: Topic count is within the required 30 to 50 topics.")
else:
    print("WARNING: Topic count should be 30 to 50.")

print("\nTopics:")
for number, topic in enumerate(history_topics, start=1):
    print(f"{number}. {topic}")
