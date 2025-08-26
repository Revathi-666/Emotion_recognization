import os
# Prevent Transformers from importing TensorFlow/Flax backends (we use PyTorch for audio pipeline)
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")

from transformers import pipeline
from typing import Dict
import numpy as np, io, librosa, soundfile as sf, threading, tempfile, subprocess
import imageio_ffmpeg

_MODEL_NAME = "superb/wav2vec2-base-superb-er"
_MAP = {"angry":"anger","happy":"happy","neutral":"neutral","sad":"sad"}

def _ffmpeg_decode_to_wav16k(audio_bytes: bytes, suffix: str) -> np.ndarray:
    in_fd = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    out_fd = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    try:
        in_fd.write(audio_bytes); in_fd.flush(); in_fd.close()
        out_fd.close()
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run([ffmpeg,"-y","-i",in_fd.name,"-ac","1","-ar","16000",out_fd.name],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        data, sr = sf.read(out_fd.name, dtype="float32", always_2d=False)
        if data.ndim > 1: data = np.mean(data, axis=1)
        return data
    finally:
        try: os.unlink(in_fd.name)
        except: pass
        try: os.unlink(out_fd.name)
        except: pass

class SpeechEmotion:
    _pipe = None
    _lock = threading.Lock()
    @classmethod
    def _get_pipe(cls):
        if cls._pipe is None:
            with cls._lock:
                if cls._pipe is None:
                    # Force PyTorch framework and CPU device to bypass TF/Keras and GPU requirements
                    cls._pipe = pipeline(
                        "audio-classification",
                        model=_MODEL_NAME,
                        framework="pt",
                        device=-1,
                    )
        return cls._pipe
    def predict_bytes(self, audio_bytes: bytes, content_type: str="audio/wav") -> Dict[str,float]:
        ct = (content_type or "audio/wav").lower()
        if "wav" in ct:
            data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
            if sr != 16000: data = librosa.resample(data, orig_sr=sr, target_sr=16000)
            if data.ndim > 1: data = np.mean(data, axis=1)
        else:
            suffix = ".webm" if "webm" in ct else ".ogg" if "ogg" in ct else ".mp3" if "mp3" in ct or "mpeg" in ct else ".bin"
            data = _ffmpeg_decode_to_wav16k(audio_bytes, suffix=suffix)
        outputs = self._get_pipe()({"array": data, "sampling_rate": 16000})
        scores: Dict[str,float] = {}
        for item in outputs:
            scores[_MAP.get(item["label"].lower(), "neutral")] = scores.get(_MAP.get(item["label"].lower(), "neutral"), 0.0) + float(item["score"])
        return scores
