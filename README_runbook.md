# EmotionX Realtime - Windows Setup Runbook

This is a comprehensive runbook for setting up and running EmotionX Realtime on any Windows machine. It includes fixes for common errors (Keras 3, TF probing, torch security requirements, caching, and browser microphone issues).

## Prerequisites

- **Windows 10/11**
- **Python 3.11** (recommended)
- **Internet access** (first run downloads HuggingFace models)
- **Microphone and camera permissions** in the browser (Chrome/Edge recommended)

## Project Layout Reference

- **Backend entry**: `app.py`
- **Frontend**: `static/index.html`, `static/app.js`, `static/style.css`
- **Models**:
  - `models/speech_emotion.py` (forced PyTorch pipeline)
  - `models/face_emotion.py` (FER)
  - `models/text_emotion.py` (Transformers)

## 1. Create Virtual Environment and Install Dependencies

Open a PowerShell window at the project root:

### Create and activate virtual environment
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install requirements
```powershell
pip install -r requirements.txt
```

### Install tf-keras shim (prevents Keras 3 complaints if TF is probed)
```powershell
.venv\Scripts\pip.exe install -U tf-keras~=2.16.0
```

### Upgrade Torch to satisfy new Transformers security requirement for .bin weights (CPU build)
```powershell
.venv\Scripts\pip.exe install -U "torch>=2.6.0" --index-url https://download.pytorch.org/whl/cpu
```

### Optional: Remove conflicting unused packages (safe to keep, but avoids pip warnings)
```powershell
.venv\Scripts\pip.exe uninstall -y facenet-pytorch torchvision
```

## 2. Important Environment Flags

We force Transformers to avoid TensorFlow and Flax:

**Already set in code** at the top of:
- `app.py`
- `models/text_emotion.py`
- `models/speech_emotion.py`

**Also set them in the shell** at run-time to be extra safe:
```powershell
$env:TRANSFORMERS_NO_TF="1"; $env:TRANSFORMERS_NO_FLAX="1";
```

## 3. Start the Server (No Reloader on Windows)

Run uvicorn in the same PowerShell:

```powershell
$env:TRANSFORMERS_NO_TF="1"; $env:TRANSFORMERS_NO_FLAX="1"; `
.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8001 --log-level info
```

> **Note**: If port 8001 is busy, use 8002.

## 4. Open the UI

1. Go to **http://127.0.0.1:8001/**
2. **Hard refresh once** to ensure latest assets load (app uses versioned URLs): **Ctrl+F5**
3. The mic section shows "Mic: On/Off" badge and a live VU bar.

## 5. Quick Test Flow

1. Click **"Start Mic"**, speak for 2–3 seconds
2. Click **"Run Now"** under "Realtime Fusion"

**Expected results**:
- UI shows a JSON response with fused scores
- Server console logs: `"/predict/fuse: audio ct=audio/wav, bytes=XXXXX"`

## 6. Known First-Run Behavior

- The first audio request may take **10–30 seconds** (model download/initialization)
- You might see a **429 from Hugging Face** on first tries; retry after ~1–2 minutes

## 7. Troubleshooting Notes

### Mic starts but Fusion says "Nothing to send"
- Speak for a couple seconds before "Run Now"
- Check browser Console for "Audio samples too short: N" (from `static/app.js`)
- Confirm you opened the UI via the server URL (not the file path)

### Audio 500 error mentioning Keras 3 / tf-keras
- Ensure tf-keras is installed and restart server
- Confirm both env flags are set in shell and in code: `TRANSFORMERS_NO_TF=1`, `TRANSFORMERS_NO_FLAX=1`

### Audio 500 error about torch.load vulnerability (CVE)
- Ensure torch >= 2.6.0 is installed (we recommend 2.8.0+cpu)

### Safetensors error for superb/wav2vec2-base-superb-er
- We removed a safetensors-forcing flag; now PyTorch .bin should load once torch is 2.6+

### 429 Hugging Face rate limit
- Wait a minute and retry; first model download sometimes triggers this

### Import/Windows reload issues
- Always run **without --reload** on Windows to avoid subprocess/env divergence

### Verify backend got audio
- In `app.py`, see logs like `"/predict/fuse: audio ct=..., bytes=..."`
- If bytes are very small or 0, check the browser Network tab that multipart has "audio: chunk.wav"

### FFmpeg not found?
- We use imageio-ffmpeg to bundle ffmpeg for non-WAV; WAV uploads won't need ffmpeg

## 8. What's Custom in This Codebase

### `models/speech_emotion.py`
- `SpeechEmotion._get_pipe()`: `pipeline("audio-classification", model=_MODEL_NAME, framework="pt", device=-1)`
- Forces PyTorch, CPU, avoids TF/Keras and GPU requirements
- WAV path uses soundfile; non-WAV uses imageio_ffmpeg to decode to 16k mono float32

### `static/app.js`
- Keeps ~1.5s of mic audio at 16kHz
- Sends WAV if ≥ ~0.25s of samples
- Shows "Audio samples too short: N" in Console if not enough audio yet

### `app.py`
- Sets TF/Flax-disable flags at the top
- `/predict/audio` and `/predict/fuse` print content-type and byte size and return clear error JSON on failures
- Serves UI at `/` and docs at `/docs`

## 9. Clean Re-run Checklist (Other Machines)

1. Clone project
2. Python 3.11
3. venv + activate
4. `pip install -r requirements.txt`
5. `pip install tf-keras~=2.16.0`
6. `pip install "torch>=2.6.0"` from CPU index
7. Start server with env flags
8. Open http://127.0.0.1:8001/, Ctrl+F5
9. Start Mic → speak 2–3s → Run Now

## 10. Optional Improvements

- **Add "Send Audio Only" button** in UI to hit `/predict/audio` directly for isolation testing
- **Cache models locally** by setting `HF_HOME` to a persistent directory if running in environments with strict bandwidth

## API Endpoints

- **GET** `/` - Main UI
- **GET** `/docs` - FastAPI documentation
- **GET** `/health` - Health check
- **POST** `/predict/text` - Text emotion analysis
- **POST** `/predict/audio` - Audio emotion analysis
- **POST** `/predict/image` - Face emotion analysis
- **POST** `/predict/fuse` - Multi-modal fusion analysis

## Supported Emotions

The system recognizes 7 emotions:
- anger
- disgust
- fear
- happy
- sad
- surprise
- neutral

---

**Need help?** Check the server console logs and browser developer console for detailed error messages.
