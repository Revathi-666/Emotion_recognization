import os
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, Dict
import numpy as np

from models.text_emotion import TextEmotion
from models.speech_emotion import SpeechEmotion
from models.face_emotion import FaceEmotion

app = FastAPI(title="EmotionX Realtime", version="1.0.0")
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def index():
    return FileResponse("static/index.html")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

TARGET_LABELS = ["anger","disgust","fear","happy","sad","surprise","neutral"]
IDX = {l:i for i,l in enumerate(TARGET_LABELS)}

class TextIn(BaseModel):
    text: str

def normalize(scores: Dict[str, float]) -> Dict[str, float]:
    vec = np.zeros(len(TARGET_LABELS), dtype=np.float32)
    for k,v in (scores or {}).items():
        if k in IDX: vec[IDX[k]] = v
    s = vec.sum()
    if s > 0: vec = vec / s
    return {TARGET_LABELS[i]: float(vec[i]) for i in range(len(TARGET_LABELS))}

@app.get("/health")
def health(): return {"ok": True}

@app.post("/predict/text")
def predict_text(payload: TextIn):
    scores = TextEmotion().predict(payload.text)
    return {"modality":"text","scores": normalize(scores)}

@app.post("/predict/audio")
async def predict_audio(file: UploadFile = File(...)):
    content = await file.read()
    try:
        ct = file.content_type or "audio/wav"
        print(f"/predict/audio: ct={ct}, bytes={len(content)}")
        scores = SpeechEmotion().predict_bytes(content, ct)
        return {"modality":"audio","scores": normalize(scores)}
    except Exception as e:
        print("/predict/audio error:", repr(e))
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    content = await file.read()
    scores = FaceEmotion().predict_bytes(content)
    return {"modality":"image","scores": normalize(scores)}

@app.post("/predict/fuse")
async def predict_fuse(text: Optional[str] = Form(None),
                       audio: Optional[UploadFile] = File(None),
                       image: Optional[UploadFile] = File(None)):
    vecs = []
    if text:
        t = normalize(TextEmotion().predict(text))
        t_vec = np.array([t[k] for k in TARGET_LABELS], dtype=np.float32)
        if float(t_vec.sum()) > 0.0:
            vecs.append(t_vec)
    if audio:
        a_bytes = await audio.read()
        try:
            ct = audio.content_type or "audio/wav"
            print(f"/predict/fuse: audio ct={ct}, bytes={len(a_bytes)}")
            a = normalize(SpeechEmotion().predict_bytes(a_bytes, ct))
            a_vec = np.array([a[k] for k in TARGET_LABELS], dtype=np.float32)
            if float(a_vec.sum()) > 0.0:
                vecs.append(a_vec)
        except Exception as e:
            print("/predict/fuse audio error:", repr(e))
            return JSONResponse({"error": f"audio failed: {e}"}, status_code=500)
    if image:
        i_bytes = await image.read()
        i = normalize(FaceEmotion().predict_bytes(i_bytes))
        i_vec = np.array([i[k] for k in TARGET_LABELS], dtype=np.float32)
        if float(i_vec.sum()) > 0.0:
            vecs.append(i_vec)
    if not vecs:
        # Return a neutral response instead of 400 so UI stays responsive
        fused = np.zeros(len(TARGET_LABELS), dtype=np.float32)
        fused[IDX["neutral"]] = 1.0
        scores = {TARGET_LABELS[i]: float(fused[i]) for i in range(len(TARGET_LABELS))}
        return {"modality":"fused","top": "neutral", "scores": scores, "note": "No valid modalities provided"}
    fused = np.mean(vecs, axis=0)
    top = TARGET_LABELS[int(np.argmax(fused))]
    scores = {TARGET_LABELS[i]: float(fused[i]) for i in range(len(TARGET_LABELS))}
    return {"modality":"fused","top": top, "scores": scores}
