import unittest

from app import predict_intent


class IntentAccuracyTests(unittest.TestCase):
    def assertIntent(self, message, expected_tag):
        tag, confidence = predict_intent(message)
        self.assertEqual(tag, expected_tag, f"confidence={confidence}")

    def test_known_questions_match_expected_topics(self):
        examples = {
            "Who is Jose Rizal?": "jose_rizal",
            "Who is Lapu-Lapu?": "lapulapu_mactan",
            "What is the Katipunan?": "katipunan",
            "Who founded La Liga Filipina?": "la_liga_filipina",
            "When was Martial Law declared?": "martial_law",
            "Who killed Magellan?": "lapulapu_mactan",
            "Why is 1521 important in Philippine history?": "magellan",
            "What happened to Bonifacio?": "andres_bonifacio",
            "What happened in EDSA People Power?": "edsa_people_power",
        }
        for message, expected_tag in examples.items():
            with self.subTest(message=message):
                self.assertIntent(message, expected_tag)

    def test_unknown_or_ambiguous_questions_fall_back(self):
        examples = [
            "What is the capital of the Philippines?",
            "Who is Marcos?",
            "What does republic mean?",
            "What happened in 1898?",
        ]
        for message in examples:
            with self.subTest(message=message):
                self.assertIntent(message, "fallback")


if __name__ == "__main__":
    unittest.main()
