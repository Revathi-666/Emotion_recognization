from typing import Dict
import numpy as np, io
from PIL import Image
import cv2  # OpenCV for TF-free face/smile detection fallback

# Try to import FER; some versions require TensorFlow which isn't available on Python 3.13
try:
    from fer import FER  # type: ignore
    _FER_AVAILABLE = True
except Exception as _e:
    FER = None  # type: ignore
    _FER_AVAILABLE = False
    _FER_IMPORT_ERROR = _e

_detector = None
_warned = False  # module-level flag to print FER warning once

# OpenCV Haar cascades (bundled with cv2)
try:
    _CV_FACE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    _CV_SMILE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_smile.xml")
    _CV_AVAILABLE = True
except Exception:
    _CV_FACE = None
    _CV_SMILE = None
    _CV_AVAILABLE = False

def _get_detector():
    global _detector
    if _detector is None and _FER_AVAILABLE:
        _detector = FER(mtcnn=False)
    return _detector

class FaceEmotion:
    def predict_bytes(self, image_bytes: bytes) -> Dict[str,float]:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        if not _FER_AVAILABLE:
            # TF-free OpenCV fallback: detect face and smiles; output simple happy/neutral
            global _warned
            if not _warned:
                msg = "[FaceEmotion] FER unavailable (likely due to TensorFlow on Py3.13). Using OpenCV Haar fallback (happy vs neutral)."
                try:
                    msg += " Details: " + repr(_FER_IMPORT_ERROR)
                except Exception:
                    pass
                print(msg)
                _warned = True
            if not _CV_AVAILABLE:
                return {}
            try:
                arr = np.array(img)
                gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
                faces = _CV_FACE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80,80)) if _CV_FACE is not None else []
                if len(faces) == 0:
                    return {}
                # choose largest face
                x,y,w,h = max(faces, key=lambda b: b[2]*b[3])
                roi_gray = gray[y:y+h, x:x+w]
                # smile detection typically works better on lower half of face
                roi_lower = roi_gray[int(h*0.5):, :]
                smiles = _CV_SMILE.detectMultiScale(roi_lower, scaleFactor=1.3, minNeighbors=22, minSize=(int(w*0.2), int(h*0.1))) if _CV_SMILE is not None else []
                if len(smiles) > 0:
                    # simple heuristic: smiling -> happy
                    return {"happy": 1.0}
                # otherwise neutral
                return {"neutral": 1.0}
            except Exception:
                return {}
        det = _get_detector()
        if det is None:
            return {}
        results = det.detect_emotions(np.array(img))
        if not results: return {}
        largest = max(results, key=lambda r: r["box"][2]*r["box"][3])
        emotions = largest.get("emotions", {})
        s = sum(emotions.values()) or 1.0
        return {k: float(v)/s for k,v in emotions.items()}
