"""
main.py
========
FastAPI app exposing the customer service platform: submit an inquiry,
get it automatically routed to the right specialized handler, and get
back a context-grounded response. Feature requests are transparently
logged as a side-effect of routing (see handlers.py).
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag_system import RAGSystem
from llm_client import GeminiClient
from router import InquiryRouter, CATEGORIES
from handlers import HandlerRegistry
from logging_utils import read_feature_requests

app = FastAPI(
    title="Customer Service Platform API",
    description="Gemini-powered support with RAG-grounded, auto-routed responses.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_router = InquiryRouter()
_rag = RAGSystem()
_llm = GeminiClient()
_handlers = HandlerRegistry(_rag, _llm)


class InquiryRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="The customer's message")


class InquiryResponse(BaseModel):
    inquiry_id: str
    category: str
    confidence: float
    response: str
    used_live_model: bool
    escalation_suggested: bool
    logged_as_feature_request: bool


@app.get("/health")
def health():
    return {
        "status": "ok",
        "llm_live": _llm.is_live,
        "kb_chunks_indexed": len(_rag.docs),
        "categories": CATEGORIES,
    }


@app.post("/inquiry", response_model=InquiryResponse)
def submit_inquiry(payload: InquiryRequest):
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Inquiry text cannot be empty")

    routing = _router.classify(text)
    result = _handlers.handle(text, routing)

    return InquiryResponse(
        inquiry_id=result.inquiry_id,
        category=result.category,
        confidence=round(routing.confidence, 4),
        response=result.response_text,
        used_live_model=result.used_live_model,
        escalation_suggested=result.escalation_suggested,
        logged_as_feature_request=result.logged,
    )


@app.get("/feature-requests")
def list_feature_requests():
    """Admin-facing endpoint: read back everything logged via the
    automated feature-request logging pipeline."""
    return {"feature_requests": read_feature_requests()}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
