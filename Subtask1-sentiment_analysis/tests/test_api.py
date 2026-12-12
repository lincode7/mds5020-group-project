"""The API contract over HTTP, and the API's agreement with the in-process Pipeline.

They need a running service, and a place where the package and its Artifact import, which
the image is. SENTIMENT_URL says where the service listens (default http://127.0.0.1:5020):

    docker exec <container> python -I -X utf8 -m unittest discover -s tests -t /app -v
"""

import json
import os
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from sentiment.pipeline import MAX_INPUT_CHARS, answer, answer_many, load_pipeline

BASE_URL = os.environ.get("SENTIMENT_URL", "http://127.0.0.1:5020").rstrip("/")
URL = BASE_URL + "/predict_sentiment"
REPLAY_SET = Path(__file__).with_name("replay_set.json")
POSITIVE = "Profit rose 12% to EUR 5 mn from EUR 3.1 a year earlier, and the company raised its outlook."
NEGATIVE = "Losses widened and the firm warned of a further fall in profit."


def post(body, content_type="application/json"):
    """(status, Content-Type, raw body) of one request; a dict is sent as JSON in UTF-8."""
    if isinstance(body, (dict, list)):
        body = json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(URL, data=body, headers={"Content-Type": content_type}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, response.headers.get("Content-Type"), response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers.get("Content-Type"), error.read()


def status_of_get(path):
    try:
        with urllib.request.urlopen(BASE_URL + path, timeout=60) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code


def api_answer(test, text):
    """The service's answer to one News Text, checked against the contract."""
    status, content_type, raw = post({"news_text": text})
    test.assertEqual(status, 200, raw)
    test.assertEqual(content_type.split(";")[0].strip(), "application/json", content_type)
    answer = json.loads(raw.decode("utf-8"))
    test.assertEqual(set(answer), {"sentiment", "probability"}, answer)
    test.assertIs(type(answer["sentiment"]), int, answer)
    test.assertIn(answer["sentiment"], (-1, 1), answer)
    test.assertIn(type(answer["probability"]), (int, float), answer)
    test.assertTrue(0 <= answer["probability"] <= 1, answer)
    return answer


def pipeline_answer(pipeline, text):
    sentiment, probability = answer(pipeline, text)
    return {"sentiment": sentiment, "probability": probability}


def assertSameAnswer(test, left, right):
    test.assertEqual(left["sentiment"], right["sentiment"])
    test.assertAlmostEqual(left["probability"], right["probability"], delta=1e-9)


class WithPipeline(unittest.TestCase):
    """The Artifact, loaded once, to answer the same texts the service does."""

    @classmethod
    def setUpClass(cls):
        cls.pipeline = load_pipeline()


class Contract(WithPipeline):
    def test_answer_is_two_fields_of_the_right_types(self):
        for text in (POSITIVE, NEGATIVE, "净利润同比增长31%", ""):
            with self.subTest(text=text):
                assertSameAnswer(self, api_answer(self, text), pipeline_answer(self.pipeline, text))

    def test_probability_belongs_to_the_predicted_sentiment(self):
        # The sentiment is the class with the larger probability, so the probability of it
        # is never below a half.
        for text in json.loads(REPLAY_SET.read_text(encoding="utf-8"))[::40]:
            answer = api_answer(self, text)
            self.assertGreaterEqual(answer["probability"], 0.5, text)
            assertSameAnswer(self, answer, pipeline_answer(self.pipeline, text))

    def test_text_in_utf8_comes_through_unchanged(self):
        # A text that arrived altered would get another answer than the Pipeline gives it.
        for text in (
            "净利润同比增长31%",
            "Café chain's profits rise — Räte steigen",
            "Profits \U0001f680 rose",
            "Ｐｒｏｆｉｔｓ rose １２％",  # fullwidth letters and digits
            " profits   rose\n\tto 5 mn ",
        ):
            with self.subTest(text=text):
                assertSameAnswer(self, api_answer(self, text), pipeline_answer(self.pipeline, text))

    def test_missing_or_mistyped_field_is_422(self):
        for body in (
            {},
            {"title": POSITIVE},
            {"News_text": POSITIVE},
            {"news_text": 5},
            {"news_text": None},
            {"news_text": True},
            {"news_text": [POSITIVE]},
            {"news_text": {"text": POSITIVE}},
        ):
            with self.subTest(body=body):
                self.assertEqual(post(body)[0], 422)

    def test_body_that_is_not_a_json_object_is_422(self):
        for body in (b"", b"{", b"profit rose", b"[1, 2]", b'"profit rose"'):
            with self.subTest(body=body):
                self.assertEqual(post(body)[0], 422)

    def test_empty_text_is_answered(self):
        # Digits are dropped and whitespace squeezed, so each of these preprocesses to nothing.
        for text in ("", " ", "\n\t", "1234", "１２３４"):
            with self.subTest(text=text):
                assertSameAnswer(self, api_answer(self, text), pipeline_answer(self.pipeline, text))

    def test_long_text_is_cut_at_4000_characters(self):
        head = (POSITIVE + " ") * 60  # longer than the cut on its own
        long_text = head + " " + NEGATIVE * 60
        self.assertGreater(len(long_text), 2 * MAX_INPUT_CHARS)
        cut = api_answer(self, head[:MAX_INPUT_CHARS])
        assertSameAnswer(self, api_answer(self, long_text), cut)  # the tail is ignored
        assertSameAnswer(self, api_answer(self, long_text[: MAX_INPUT_CHARS + 1]), cut)  # and so is one more
        assertSameAnswer(self, cut, pipeline_answer(self.pipeline, head[:MAX_INPUT_CHARS]))

    def test_the_service_has_no_other_endpoint(self):
        self.assertEqual(status_of_get("/predict_sentiment"), 405)
        for path in ("/", "/docs", "/openapi.json", "/health"):
            with self.subTest(path=path):
                self.assertEqual(status_of_get(path), 404)


class AgreesWithPipeline(WithPipeline):
    def test_replay_set_answers_match_the_pipeline(self):
        # Every tenth row of the Replay Set, one request each, against the Pipeline answering
        # the same rows in one batch.
        texts = json.loads(REPLAY_SET.read_text(encoding="utf-8"))[::10]
        sentiments, probabilities = answer_many(self.pipeline, texts)
        for text, sentiment, probability in zip(texts, sentiments.tolist(), probabilities.tolist()):
            answer = api_answer(self, text)
            self.assertEqual(answer["sentiment"], int(sentiment), text)
            self.assertAlmostEqual(answer["probability"], float(probability), delta=1e-9, msg=text)


if __name__ == "__main__":
    unittest.main()
