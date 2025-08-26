import os
# Ensure Transformers does not try to use TensorFlow/Flax backends (avoids Keras 3 error)
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")

from transformers import pipeline
from typing import Dict, List
import threading

_MODEL_NAME = "bhadresh-savani/distilbert-base-uncased-emotion"
_MAP = {"anger":"anger","disgust":"disgust","fear":"fear","joy":"happy","love":"happy","sadness":"sad","surprise":"surprise"}

class TextEmotion:
    _pipe = None
    _lock = threading.Lock()
    @classmethod
    def _get_pipe(cls):
        if cls._pipe is None:
            with cls._lock:
                if cls._pipe is None:
                    cls._pipe = pipeline("text-classification", model=_MODEL_NAME, return_all_scores=True)
        return cls._pipe
    def predict(self, text: str) -> Dict[str,float]:
        pipe = self._get_pipe()
        outputs: List[dict] = pipe(text, truncation=True)[0]
        scores = {}
        for item in outputs:
            lbl = item["label"].lower()
            score = float(item["score"])
            scores[_MAP.get(lbl, "neutral")] = scores.get(_MAP.get(lbl, "neutral"), 0.0) + score
        return scores
