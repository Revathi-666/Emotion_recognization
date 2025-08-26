# EmotionX Realtime — Text + Speech + Face Emotion Recognition
Run locally:
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
Open http://127.0.0.1:8000 (UI), /docs for API.
