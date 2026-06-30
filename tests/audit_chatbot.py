import json
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import match_topic  # noqa: E402


EVAL_PATH = Path(__file__).with_name("chatbot_eval.json")
PASSING_STATUSES = {"answered", "answered_low_confidence"}


def load_cases():
    with open(EVAL_PATH, "r", encoding="utf-8") as file:
        return json.load(file)["tests"]


def contains_expected_answer(response, expected_fragments):
    response_lower = response.lower()
    return all(fragment.lower() in response_lower for fragment in expected_fragments)


def pct(passed, total):
    if total == 0:
        return 100.0
    return round((passed / total) * 100, 2)


def main():
    cases = load_cases()
    metrics = {
        "topic": [0, 0],
        "answer": [0, 0],
        "fallback": [0, 0],
        "unsupported": [0, 0],
        "ambiguous": [0, 0],
        "overall": [0, 0],
    }
    failures = []

    for case in cases:
        result = match_topic(case["question"])
        case_type = case["type"]
        checks = []

        if case_type == "supported":
            topic_ok = (
                result["status"] in PASSING_STATUSES
                and result["matched_topic"] == case["expected_topic"]
            )
            answer_ok = contains_expected_answer(
                result["response"],
                case.get("expected_answer_contains", []),
            )
            checks.extend([topic_ok, answer_ok])
            metrics["topic"][0] += int(topic_ok)
            metrics["topic"][1] += 1
            metrics["answer"][0] += int(answer_ok)
            metrics["answer"][1] += 1

        elif case_type == "unsupported":
            unsupported_ok = result["status"] == case["expected_status"]
            checks.append(unsupported_ok)
            metrics["unsupported"][0] += int(unsupported_ok)
            metrics["unsupported"][1] += 1
            metrics["fallback"][0] += int(unsupported_ok)
            metrics["fallback"][1] += 1

        elif case_type == "ambiguous":
            ambiguous_ok = result["status"] == case["expected_status"]
            checks.append(ambiguous_ok)
            metrics["ambiguous"][0] += int(ambiguous_ok)
            metrics["ambiguous"][1] += 1
            metrics["fallback"][0] += int(ambiguous_ok)
            metrics["fallback"][1] += 1

        passed_case = all(checks)
        metrics["overall"][0] += int(passed_case)
        metrics["overall"][1] += 1

        if not passed_case:
            failures.append({
                "question": case["question"],
                "type": case_type,
                "expected_topic": case.get("expected_topic"),
                "expected_status": case.get("expected_status"),
                "actual_topic": result["matched_topic"],
                "actual_status": result["status"],
                "confidence": result["confidence"],
            })

    print("Philippine History Chatbot Audit")
    print(f"Test cases: {len(cases)}")
    print(f"Topic accuracy: {pct(*metrics['topic'])}%")
    print(f"Answer accuracy: {pct(*metrics['answer'])}%")
    print(f"Fallback accuracy: {pct(*metrics['fallback'])}%")
    print(f"Unsupported question accuracy: {pct(*metrics['unsupported'])}%")
    print(f"Ambiguous question accuracy: {pct(*metrics['ambiguous'])}%")
    print(f"Overall accuracy: {pct(*metrics['overall'])}%")

    if pct(*metrics["overall"]) >= 90.0:
        print("PASSED: 90% accuracy reached")
    else:
        print("FAILED: Accuracy below 90%")
        print("\nFailed test cases:")
        for failure in failures[:50]:
            print(json.dumps(failure, ensure_ascii=False))
        if len(failures) > 50:
            print(f"... and {len(failures) - 50} more failures")
        sys.exit(1)


if __name__ == "__main__":
    main()
