"""Throwaway probe of the running service's edge cases, from inside the container.

    docker exec -i <container> python -I -X utf8 - < explore_api.py
"""

import http.client
import json
import time

URL = ("127.0.0.1", 5020)


def post(body, content_type="application/json"):
    connection = http.client.HTTPConnection(*URL, timeout=30)
    if isinstance(body, (dict, list)):
        body = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": content_type} if content_type else {}
    connection.request("POST", "/predict_sentiment", body=body, headers=headers)
    response = connection.getresponse()
    raw = response.read()
    connection.close()
    return response.status, response.getheader("Content-Type"), raw[:140]


CASES = [
    ("ok", {"news_text": "Profit rose 12%"}),
    ("chinese", {"news_text": "净利润同比增长31%"}),
    ("missing field", {}),
    ("int", {"news_text": 5}),
    ("list", {"news_text": ["a"]}),
    ("null", {"news_text": None}),
    ("bool", {"news_text": True}),
    ("object", {"news_text": {"a": 1}}),
    ("empty string", {"news_text": ""}),
    ("spaces", {"news_text": "   "}),
    ("extra field", {"news_text": "Profit rose", "other": 1}),
    ("malformed json", b'{"news_text": '),
    ("not json", b"hello"),
    ("empty body", b""),
    ("array body", b"[1,2]"),
    ("invalid utf-8", b'{"news_text": "\xff\xfe"}'),
    ("lone surrogate escape", b'{"news_text": "\\ud800"}'),
    ("emoji", {"news_text": "Profit \U0001f680 rose"}),
    ("control chars", {"news_text": "a\u0000b\u0001c\u007f"}),
    ("4000+ chars", {"news_text": "profit " * 600}),
]
for name, body in CASES:
    print(f"{name:24} ->", post(body))

print("text/plain content type ->", post({"news_text": "Profit rose"}, "text/plain"))
print("no content type         ->", post({"news_text": "Profit rose"}, None))
print("charset in type         ->", post({"news_text": "Profit rose"}, "application/json; charset=utf-8"))

connection = http.client.HTTPConnection(*URL, timeout=30)
connection.request("GET", "/predict_sentiment")
response = connection.getresponse()
print("GET ->", response.status, response.read()[:80])
connection.close()
for path in ("/", "/docs", "/openapi.json", "/health"):
    connection = http.client.HTTPConnection(*URL, timeout=30)
    connection.request("GET", path)
    response = connection.getresponse()
    print(f"GET {path:16} ->", response.status)
    connection.close()

body = json.dumps({"news_text": "Profit rose 12% to EUR 5 mn"}).encode()
samples = []
for _ in range(2000):
    connection = http.client.HTTPConnection(*URL, timeout=30)
    before = time.perf_counter()
    for _ in range(1):
        connection.request("POST", "/predict_sentiment", body=body)
        connection.getresponse().read()
    samples.append(time.perf_counter() - before)
    connection.close()
samples.sort()
print(f"same English row x2000, fresh connections: p50 {1000 * samples[1000]:.2f} ms, p99 {1000 * samples[1980]:.2f} ms")
