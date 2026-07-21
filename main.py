import json
import os
import re
import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List
from groq import Groq

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("grounded-qa")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
MODEL = "llama-3.3-70b-versatile"

client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

app = FastAPI(title="SafeAnswer AI - Grounded QA API")

# CORS - required by spec
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Chunk(BaseModel):
    chunk_id: str
    text: str


class GroundedRequest(BaseModel):
    question: str
    chunks: List[Chunk] = []


IDK_ANSWER = "I don't know"


def unanswerable_response():
    return {
        "answer": IDK_ANSWER,
        "citations": [],
        "confidence": 0.0,
        "answerable": False,
    }


SYSTEM_PROMPT = """You are a strictly grounded question-answering engine used in a medical/legal compliance system. You must answer using ONLY the information contained in the provided context chunks. You must NEVER use outside knowledge, training data, or assumptions beyond what is explicitly written in the chunks.

Respond with ONLY a single valid JSON object, no markdown, no code fences, no extra text, in exactly this shape:
{
  "answer": "<string>",
  "citations": ["<chunk_id>", ...],
  "confidence": <float between 0.0 and 1.0>,
  "answerable": <true or false>
}

Rules you MUST follow exactly:
1. If the question cannot be answered using only the provided chunks, return:
   - "answerable": false
   - "answer": "I don't know"
   - "citations": [] (empty array)
   - "confidence": a value less than or equal to 0.3 (use 0.0 if there is no relevant information at all)
2. If the question CAN be answered from the chunks:
   - "answerable": true
   - "answer": a concise answer using only facts stated in the chunks
   - "citations": the chunk_id(s) (only from the chunk_ids given to you) that support the answer
   - "confidence": a value between 0.0 and 1.0 reflecting how directly and completely the chunks support the answer (use high values like 0.85-0.99 only when the chunks state the answer clearly and directly)
3. Never invent or reference a chunk_id that was not given to you.
4. Never blend in outside knowledge, even if you personally know the answer to be true - if it is not in the chunks, treat it as unanswerable.
5. Output raw JSON only. No prose, no explanation, no markdown fences.
"""


def build_user_message(question: str, chunks: List[Chunk]) -> str:
    lines = [f"Question: {question}", "", "Context chunks:"]
    for c in chunks:
        lines.append(f'[{c.chunk_id}] {c.text}')
    lines.append("")
    lines.append("Respond with the JSON object only.")
    return "\n".join(lines)


def extract_json(text: str):
    """Groq JSON mode should already return clean JSON, but strip
    any stray markdown fences just in case."""
    text = text.strip()
    text = re.sub(r"^```(json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    return json.loads(text)


def call_llm(question: str, chunks: List[Chunk]):
    if client is None:
        raise RuntimeError("GROQ_API_KEY not configured")

    completion = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_message(question, chunks)},
        ],
        temperature=0,
        max_tokens=500,
        response_format={"type": "json_object"},
        timeout=4.0,
    )
    raw = completion.choices[0].message.content
    return extract_json(raw)


def validate_and_sanitize(result: dict, chunks: List[Chunk]) -> dict:
    """Never trust the model output blindly - enforce every rule server-side."""
    valid_ids = {c.chunk_id for c in chunks}

    answerable = bool(result.get("answerable", False))
    answer = result.get("answer", IDK_ANSWER)
    citations = result.get("citations", [])
    confidence = result.get("confidence", 0.0)

    if not isinstance(citations, list):
        citations = []
    # drop any hallucinated chunk ids - never trust the model here
    citations = [c for c in citations if isinstance(c, str) and c in valid_ids]

    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    # If model claimed answerable but we stripped all citations as invalid,
    # or gave no citations at all, we cannot trust the grounding - fall back.
    if answerable and not citations:
        return unanswerable_response()

    if not answerable:
        return unanswerable_response()

    # exact case-insensitive check isn't required here since answerable=True,
    # but guard against the model saying "I don't know" while answerable=True
    if answer.strip().lower() == IDK_ANSWER.lower():
        return unanswerable_response()

    return {
        "answer": answer,
        "citations": citations,
        "confidence": round(confidence, 4),
        "answerable": True,
    }


@app.post("/grounded-answer")
async def grounded_answer(request: Request):
    # Handle malformed / empty input gracefully instead of raising 4xx/5xx
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(content=unanswerable_response())

    try:
        payload = GroundedRequest(**body)
    except Exception:
        return JSONResponse(content=unanswerable_response())

    question = (payload.question or "").strip()
    chunks = payload.chunks or []

    if not question or not chunks:
        return JSONResponse(content=unanswerable_response())

    try:
        raw_result = call_llm(question, chunks)
        final = validate_and_sanitize(raw_result, chunks)
    except Exception as e:
        logger.exception("grounded_answer failed, falling back to unanswerable: %s", e)
        final = unanswerable_response()

    return JSONResponse(content=final)


@app.get("/")
async def health():
    return {"status": "ok", "service": "grounded-qa-api"}
