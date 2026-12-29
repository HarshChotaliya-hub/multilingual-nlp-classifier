import joblib

from .data import ROOT

DEFAULT_MODEL = ROOT / "artifacts" / "model.joblib"
MAX_TEXT_LENGTH = 4000


class Predictor:
    def __init__(self, path=DEFAULT_MODEL):
        # Only load artifacts from a trusted source. Joblib uses pickle.
        bundle = joblib.load(path)
        self.model = bundle["model"]
        self.labels = bundle["labels"]

    def predict(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        if len(text) > MAX_TEXT_LENGTH:
            raise ValueError(f"text must be at most {MAX_TEXT_LENGTH} characters")
        probabilities = self.model.predict_proba([text])[0]
        index = int(probabilities.argmax())
        label = int(self.model.classes_[index])
        return {"label": self.labels[label], "score": float(probabilities[index])}
