import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pandas as pd

from small_model.api import handler_for
from small_model.data import DEFAULT_DATA, load_data, split_data
from small_model.inference import Predictor
from small_model.train import make_model
import joblib


class DataTests(unittest.TestCase):
    def test_group_split_is_disjoint_and_reproducible(self):
        data = load_data()
        splits = split_data(data)
        groups = [set(part.group_id) for part in splits]
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        self.assertEqual(sum(map(len, splits)), len(data))
        self.assertEqual([set(p.group_id) for p in split_data(data)], groups)
        for part in splits:
            self.assertEqual(set(part.language), {"en", "hi"})
            self.assertEqual(set(part.label), {0, 1})

    def test_rejects_conflicting_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            pd.DataFrame([
                {"group_id": "a", "language": "en", "label": 0, "text": "one"},
                {"group_id": "a", "language": "hi", "label": 1, "text": "दो"},
            ]).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_data(path)

    def test_rejects_duplicate_across_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            pd.DataFrame([
                {"group_id": "a", "language": "en", "label": 0, "text": " Same "},
                {"group_id": "b", "language": "en", "label": 0, "text": "same"},
            ]).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_data(path)


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        frame = load_data(DEFAULT_DATA)
        model = make_model("word_char", 0.5, 21)
        model.fit(frame.text, frame.label)
        path = Path(cls.tmp.name) / "model.joblib"
        joblib.dump({"model": model, "labels": {0: "not_relevant", 1: "relevant"}}, path)
        cls.predictor = Predictor(path)
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(cls.predictor))
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()
        cls.tmp.cleanup()

    def test_health(self):
        with urlopen(self.url + "/health") as response:
            self.assertEqual(json.load(response)["status"], "ok")

    def test_prediction(self):
        body = json.dumps({"text": "I trained a regression model in Python"}).encode()
        request = Request(self.url + "/predict", data=body,
                          headers={"Content-Type": "application/json"})
        with urlopen(request) as response:
            result = json.load(response)
        self.assertIn(result["label"], {"relevant", "not_relevant"})
        self.assertTrue(0 <= result["score"] <= 1)
        self.assertIn(self.predictor.predict("मैंने डेटा का विश्लेषण किया।")["label"],
                      {"relevant", "not_relevant"})

    def test_invalid_input(self):
        for body in (b'{"text":""}', b'{"text":42}', b'not json', b'[]'):
            request = Request(self.url + "/predict", data=body)
            with self.assertRaises(HTTPError) as caught:
                urlopen(request)
            self.assertEqual(caught.exception.code, 400)
        with self.assertRaises(ValueError):
            self.predictor.predict("x" * 4001)


if __name__ == "__main__":
    unittest.main()
