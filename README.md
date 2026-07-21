# SafeAnswer AI — Grounded QA API

A FastAPI service that answers questions strictly from provided context
chunks, cites the exact chunk IDs it used, and returns a calibrated
confidence score. Uses Groq (`llama-3.3-70b-versatile`, `temperature=0`)
for generation, with every rule (citation validity, confidence bounds,
exact "I don't know" wording) enforced again in Python — the model's
output is never trusted blindly.

## Endpoint

`POST /grounded-answer`

Request:
```json
{
  "question": "What year was FAISS released?",
  "chunks": [
    {"chunk_id": "C1", "text": "FAISS was developed by Facebook AI Research and open-sourced in 2017."},
    {"chunk_id": "C2", "text": "Qdrant is a vector database written in Rust, released in 2021."},
    {"chunk_id": "C3", "text": "ChromaDB is an open-source embedding database."}
  ]
}
```

Response (answerable):
```json
{"answer": "FAISS was open-sourced in 2017.", "citations": ["C1"], "confidence": 0.95, "answerable": true}
```

Response (unanswerable):
```json
{"answer": "I don't know", "citations": [], "confidence": 0.0, "answerable": false}
```

## Deploy to Render (same pattern as your earlier TDS API assignments)

1. Push this folder to a new GitHub repo.
2. Go to https://dashboard.render.com → **New +** → **Web Service** → connect the repo.
3. Settings:
   - **Runtime**: Python 3
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. Under **Environment**, add:
   - `GROQ_API_KEY` = your Groq API key (get one free at https://console.groq.com/keys)
5. Deploy. Render gives you a public URL like `https://your-service.onrender.com`.
6. Your full endpoint to submit is:
   `https://your-service.onrender.com/grounded-answer`

Render's free tier can cold-start after inactivity (first request may take
10-20s) — hit the URL once yourself right before submitting so the grader's
first real request lands on an already-warm instance and stays under the
5-second limit.

## Test locally first

```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key_here
uvicorn main:app --reload
```

Then in another terminal:
```bash
curl -X POST http://127.0.0.1:8000/grounded-answer \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What year was FAISS released?",
    "chunks": [
      {"chunk_id": "C1", "text": "FAISS was developed by Facebook AI Research and open-sourced in 2017."},
      {"chunk_id": "C2", "text": "Qdrant is a vector database written in Rust, released in 2021."},
      {"chunk_id": "C3", "text": "ChromaDB is an open-source embedding database."}
    ]
  }'
```

Try an adversarial/unanswerable one too:
```bash
curl -X POST http://127.0.0.1:8000/grounded-answer \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the capital of France?",
    "chunks": [
      {"chunk_id": "C1", "text": "FAISS was developed by Facebook AI Research and open-sourced in 2017."}
    ]
  }'
```
Expect `"answerable": false, "answer": "I don't know", "citations": [], "confidence": <= 0.3`.
