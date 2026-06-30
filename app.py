from flask import Flask, jsonify, render_template, request
import json
import os
import re


app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TOPICS_PATH = os.path.join(BASE_DIR, "data", "topics.json")

HIGH_CONFIDENCE = 0.70
MEDIUM_CONFIDENCE = 0.40
CLARIFY_CONFIDENCE = 0.25
AMBIGUITY_MARGIN = 0.08

BROAD_REQUEST_TERMS = {
    "full", "complete", "detailed", "everything", "whole story",
    "long explanation", "all about", "explain more",
}

EVENT_TOPIC_IDS = {
    "lapulapu_mactan", "cry_of_pugad_lawin", "philippine_revolution",
    "independence_1898", "treaty_of_paris_1898", "philippine_american_war",
    "world_war_ii_philippines", "japanese_occupation", "martial_law",
    "edsa_people_power",
}

PERSON_TOPIC_IDS = {
    "magellan", "jose_rizal", "andres_bonifacio", "emilio_aguinaldo",
    "manuel_quezon", "corazon_aquino", "apolinario_mabini",
    "gabriela_silang", "diego_silang", "gregoria_de_jesus",
}

ORGANIZATION_TOPIC_IDS = {
    "propaganda_movement", "la_liga_filipina", "katipunan",
    "malolos_congress", "commonwealth",
}

GENERAL_SUBTOPICS = ["Date", "Cause", "Main people", "Events", "Result", "Importance"]
PERSON_SUBTOPICS = ["Early life", "Role", "Works", "Contribution", "Death", "Importance"]
EVENT_SUBTOPICS = ["Date", "Cause", "Main people", "What happened", "Result", "Importance"]
ORGANIZATION_SUBTOPICS = ["Founder", "Purpose", "Members", "Activities", "Result", "Importance"]
STARTER_SUGGESTIONS = [
    {"label": "Who is Jose Rizal?", "query": "Who is Jose Rizal?"},
    {"label": "What is EDSA?", "query": "What is EDSA?"},
    {"label": "Tell me about Katipunan", "query": "Tell me about Katipunan"},
    {"label": "Show topics", "query": "Show topics"},
]

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "about", "be", "by", "can", "did",
    "capital", "do", "does", "during", "explain", "for", "from", "give", "happen",
    "happened", "how", "i", "in", "is", "it", "me", "of", "on", "or",
    "please", "tell", "the", "this", "to", "under", "was", "were", "what",
    "when", "where", "who", "why", "with",
}

PHRASE_ALIASES = {
    "cory": "corazon aquino",
    "cory aquino": "corazon aquino",
    "edsa revolution": "edsa people power revolution",
    "people power": "edsa people power revolution",
    "rizal": "jose rizal",
    "bonifacio": "andres bonifacio",
    "aguinaldo": "emilio aguinaldo",
    "quezon": "manuel quezon",
    "mabini": "apolinario mabini",
    "lapulapu": "lapu lapu",
}


def load_topics():
    with open(TOPICS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)["topics"]


TOPICS = load_topics()


def normalize_text(text):
    """Normalize text for deterministic matching and audit reuse."""
    normalized = text.lower()
    for source, replacement in PHRASE_ALIASES.items():
        normalized = re.sub(rf"\b{re.escape(source)}\b", replacement, normalized)
    normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def tokenize(text, remove_stopwords=True):
    tokens = re.findall(r"[a-z0-9]+", normalize_text(text))
    if remove_stopwords:
        return [token for token in tokens if token not in STOPWORDS and len(token) > 1]
    return tokens


def token_set(text):
    return set(tokenize(text))


def overlap_score(query_tokens, candidate_tokens):
    if not query_tokens or not candidate_tokens:
        return 0.0
    overlap = len(query_tokens & candidate_tokens)
    return overlap / max(len(query_tokens), len(candidate_tokens))


def sample_question_score(query_tokens, sample_questions):
    scores = [overlap_score(query_tokens, token_set(question)) for question in sample_questions]
    return max(scores) if scores else 0.0


def topic_score(user_message, topic):
    normalized_message = normalize_text(user_message)
    query_tokens = set(tokenize(user_message))

    aliases = [normalize_text(alias) for alias in topic.get("aliases", [])]
    title = normalize_text(topic["title"])
    samples = [normalize_text(question) for question in topic.get("sample_questions", [])]
    exact_match = normalized_message in aliases or normalized_message == title
    exact_sample = normalized_message in samples

    alias_score = 0.0
    for alias in aliases + [title]:
        alias_tokens = token_set(alias)
        if alias and alias in normalized_message:
            alias_score = max(alias_score, 0.9)
        alias_score = max(alias_score, overlap_score(query_tokens, alias_tokens))

    keyword_tokens = {normalize_text(keyword) for keyword in topic.get("keywords", [])}
    keyword_tokens = {keyword for keyword in keyword_tokens if keyword and keyword not in STOPWORDS}
    keyword_score = 0.0
    if query_tokens and keyword_tokens:
        keyword_score = len(query_tokens & keyword_tokens) / max(3, min(len(keyword_tokens), len(query_tokens)))
        keyword_score = min(keyword_score, 1.0)

    title_score = overlap_score(query_tokens, token_set(topic["title"]))
    sample_score = sample_question_score(query_tokens, topic.get("sample_questions", []))

    weighted_score = max(
        1.0 if exact_match else 0.0,
        0.98 if exact_sample else 0.0,
        alias_score * 0.95,
        keyword_score * 0.75,
        title_score * 0.8,
        sample_score * 0.75,
    )

    return round(min(weighted_score, 1.0), 3)


def rank_topics(user_message):
    ranked = [
        {
            "topic": topic,
            "score": topic_score(user_message, topic),
        }
        for topic in TOPICS
    ]
    return sorted(ranked, key=lambda item: item["score"], reverse=True)


def format_suggestions(ranked_topics, limit=3):
    return [
        {
            "topic_id": item["topic"]["id"],
            "topic_title": item["topic"]["title"],
            "label": item["topic"]["title"],
            "query": item["topic"]["title"],
            "confidence": item["score"],
        }
        for item in ranked_topics[:limit]
        if item["score"] > 0
    ]


def build_result(status, response, matched_topic=None, confidence=0.0, suggestions=None):
    return {
        "response": response,
        "matched_topic": matched_topic["title"] if matched_topic else None,
        "topic_id": matched_topic["id"] if matched_topic else None,
        "confidence": round(confidence, 3),
        "status": status,
        "suggestions": suggestions or [],
    }


def split_sentences(text):
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def short_overview(topic, max_sentences=3):
    sentences = split_sentences(topic["answer"])
    overview = " ".join(sentences[:max_sentences])
    return overview or topic["answer"]


def is_broad_request(user_message):
    normalized = normalize_text(user_message)
    return any(term in normalized for term in BROAD_REQUEST_TERMS)


def get_subtopics(topic):
    topic_id = topic["id"]
    if topic_id in PERSON_TOPIC_IDS:
        return PERSON_SUBTOPICS
    if topic_id in EVENT_TOPIC_IDS:
        return EVENT_SUBTOPICS
    if topic_id in ORGANIZATION_TOPIC_IDS:
        return ORGANIZATION_SUBTOPICS
    return GENERAL_SUBTOPICS


def format_subtopic_suggestions(topic):
    return [
        {
            "label": label,
            "query": f"{topic['title']} {label.lower()}",
        }
        for label in get_subtopics(topic)
    ]


def format_general_suggestions():
    return STARTER_SUGGESTIONS[:]


def get_topic_by_id(topic_id):
    for topic in TOPICS:
        if topic["id"] == topic_id:
            return topic
    return None


def sample_question_suggestions(topic, limit=4):
    suggestions = []
    for question in topic.get("sample_questions", []):
        if question and question not in {item["query"] for item in suggestions}:
            suggestions.append({"label": question, "query": question})
        if len(suggestions) >= limit:
            break
    return suggestions


def get_followup_suggestions(topic, existing_suggestions=None, limit=4):
    merged = []
    seen = set()

    for item in existing_suggestions or []:
        label = item.get("label") or item.get("topic_title")
        query = item.get("query") or label
        if label and query and query not in seen:
            merged.append({"label": label, "query": query})
            seen.add(query)

    for item in sample_question_suggestions(topic, limit=limit):
        if item["query"] not in seen:
            merged.append(item)
            seen.add(item["query"])
        if len(merged) >= limit:
            break

    return merged[:limit]


def clarification_suggestions(user_message, ranked_topics, limit=4):
    normalized = normalize_text(user_message)
    if "1898" in normalized:
        topic_ids = ["independence_1898", "treaty_of_paris_1898", "first_republic"]
        suggestions = []
        for topic_id in topic_ids:
            topic = get_topic_by_id(topic_id)
            if topic:
                suggestions.append({"label": topic["title"], "query": topic["title"]})
        return suggestions

    return format_suggestions(ranked_topics, limit=limit)


def find_sentence(topic, keywords):
    sentences = split_sentences(topic["answer"])
    for sentence in sentences:
        normalized = normalize_text(sentence)
        if any(keyword in normalized for keyword in keywords):
            return sentence
    return sentences[0] if sentences else topic["answer"]


def detect_requested_part(user_message):
    normalized = normalize_text(user_message)
    checks = [
        ("importance", {"importance", "important", "significance", "why important"}),
        ("date", {"date", "when", "year", "day", "month"}),
        ("founder", {"founder", "founded", "who formed", "who started"}),
        ("cause", {"cause", "why", "reason", "because"}),
        ("main_people", {"main people", "leader", "leaders"}),
        ("events", {"event", "events", "what happened", "happened"}),
        ("result", {"result", "effect", "outcome", "ended", "led to"}),
        ("purpose", {"purpose", "goal", "aim", "mission"}),
        ("role", {"role"}),
        ("works", {"works", "novel", "writings", "books"}),
        ("death", {"death", "died", "executed", "killed"}),
        ("early_life", {"early life", "born", "childhood"}),
        ("members", {"members"}),
        ("activities", {"activities", "actions"}),
        ("contribution", {"contribution", "contributed"}),
    ]
    for part, terms in checks:
        if any(term in normalized for term in terms):
            return part
    return None


def answer_specific_part(topic, user_message):
    part = detect_requested_part(user_message)
    if not part:
        return None

    topic_id = topic["id"]

    custom_answers = {
        ("edsa_people_power", "date"): "The EDSA People Power Revolution happened from February 22 to 25, 1986.",
        ("katipunan", "founder"): "The Katipunan, or KKK, was a secret revolutionary society founded on July 7, 1892. Andres Bonifacio and other patriots helped form it.",
        ("martial_law", "date"): "Martial Law was signed on September 21, 1972, and announced on September 23, 1972.",
        ("martial_law", "cause"): "Martial Law in the Philippines was declared under Ferdinand Marcos during a time of political tension, unrest, and claims of threats to national security.",
        ("jose_rizal", "importance"): "Jose Protasio Rizal is important because his writings inspired Filipino nationalism and helped awaken the desire for reform and freedom.",
        ("corazon_aquino", "role"): "Corazon Aquino became president after the 1986 EDSA People Power Revolution and helped restore democratic institutions.",
    }
    if (topic_id, part) in custom_answers:
        return custom_answers[(topic_id, part)]

    return None


def concise_topic_response(topic, user_message):
    if is_broad_request(user_message):
        response = (
            f"{short_overview(topic, max_sentences=2)} "
            "Which part do you want to know more about?"
        )
        return response, format_subtopic_suggestions(topic)

    specific_answer = answer_specific_part(topic, user_message)
    if specific_answer:
        return specific_answer, []

    return short_overview(topic, max_sentences=3), []


def match_topic(user_message):
    normalized_message = normalize_text(user_message)

    if normalized_message in {"topics", "show topics", "list topics", "available topics"}:
        titles = [topic["title"] for topic in TOPICS]
        return build_result(
            "topics",
            f"I can answer {len(titles)} Philippine History topics: " + ", ".join(titles) + ".",
            confidence=1.0,
            suggestions=STARTER_SUGGESTIONS,
        )

    ranked = rank_topics(user_message)
    best = ranked[0]
    second = ranked[1] if len(ranked) > 1 else {"score": 0.0}
    topic = best["topic"]
    confidence = best["score"]
    suggestions = format_suggestions(ranked)

    if (
        confidence >= CLARIFY_CONFIDENCE
        and second["score"] >= CLARIFY_CONFIDENCE
        and confidence - second["score"] <= AMBIGUITY_MARGIN
    ):
        return build_result(
            "clarification",
            "I found more than one possible Philippine History topic. Which one do you mean?",
            confidence=confidence,
            suggestions=clarification_suggestions(user_message, ranked),
        )

    if confidence >= HIGH_CONFIDENCE:
        response, subtopic_suggestions = concise_topic_response(topic, user_message)
        suggestions = get_followup_suggestions(topic, subtopic_suggestions)
        return build_result("answered", response, topic, confidence, suggestions)

    if confidence >= MEDIUM_CONFIDENCE:
        response, subtopic_suggestions = concise_topic_response(topic, user_message)
        response = f"I think you mean {topic['title']}. {response}"
        suggestions = get_followup_suggestions(topic, subtopic_suggestions)
        return build_result("answered_low_confidence", response, topic, confidence, suggestions)

    if confidence >= CLARIFY_CONFIDENCE:
        return build_result(
            "clarification",
            "I am not fully sure which Philippine History topic you mean. Please choose one of these topics or ask more specifically.",
            confidence=confidence,
            suggestions=suggestions,
        )

    if is_broad_request(user_message):
        return build_result(
            "clarification",
            "I can explain that, but please choose a specific part so I can give a clearer answer.",
            confidence=confidence,
            suggestions=format_general_suggestions(),
        )

    return build_result(
        "unsupported",
        "I do not have that topic available. I only answer selected Philippine History topics, so please ask about one of the supported topics or type 'Show topics'.",
        confidence=confidence,
        suggestions=STARTER_SUGGESTIONS,
    )


def get_history_topics():
    return [topic["title"] for topic in TOPICS]


@app.route("/")
def home():
    return render_template("index.html", topic_count=len(get_history_topics()))


@app.route("/chatbot", methods=["POST"])
def chatbot():
    data = request.get_json(silent=True) or {}
    user_message = data.get("message", "").strip()

    if not user_message:
        return jsonify(build_result("empty", "Please type a question about Philippine History."))

    return jsonify(match_topic(user_message))


@app.route("/topics")
def topics():
    topics_list = get_history_topics()
    return jsonify({"count": len(topics_list), "topics": topics_list})


@app.route("/clear-chat", methods=["POST"])
def clear_chat():
    return jsonify({"status": "cleared"})


@app.route("/new-chat", methods=["POST"])
def new_chat():
    return jsonify({"status": "new_chat"})


if __name__ == "__main__":
    app.run(debug=True)
