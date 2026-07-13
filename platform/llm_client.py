"""
llm_client.py
==============
Wraps Google's Gemini API (via the current `google-genai` SDK) for
generating customer-facing responses grounded in retrieved RAG context.

OFFLINE FALLBACK: this sandbox has no network access to
generativelanguage.googleapis.com, so a live Gemini call cannot succeed
here. `GeminiClient.generate()` makes a genuine API call when a
`GEMINI_API_KEY` is set and the network is reachable; when it isn't (no
key, or the request fails), it falls back to a deterministic,
template-based response built from the same retrieved context, so the
rest of the pipeline (routing, RAG, handlers, logging) can be exercised
and tested end-to-end without a live key. Swapping in a real key needs no
code change elsewhere -- `generate()` is the only integration point every
handler calls.
"""

import os
import re
from dataclasses import dataclass
from typing import Optional

try:
    from google import genai
    _GENAI_AVAILABLE = True
except ImportError:
    _GENAI_AVAILABLE = False


@dataclass
class LLMResponse:
    text: str
    used_live_model: bool
    model_name: str


SYSTEM_PROMPT = (
    "You are a helpful, concise customer support assistant. Answer the "
    "customer's question using ONLY the provided context. If the context "
    "doesn't cover the question, say so honestly and offer to escalate to "
    "a human agent rather than guessing."
)


class GeminiClient:
    def __init__(self, model_name: str = "gemini-2.0-flash", api_key: Optional[str] = None):
        self.model_name = model_name
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        self._client = None
        if _GENAI_AVAILABLE and self.api_key:
            try:
                self._client = genai.Client(api_key=self.api_key)
            except Exception:
                self._client = None

    @property
    def is_live(self) -> bool:
        return self._client is not None

    def generate(self, query: str, context: str, category: str) -> LLMResponse:
        if self._client is not None:
            try:
                prompt = (
                    f"{SYSTEM_PROMPT}\n\nCategory: {category}\n\n"
                    f"Context:\n{context}\n\nCustomer question: {query}\n\nAnswer:"
                )
                result = self._client.models.generate_content(
                    model=self.model_name, contents=prompt
                )
                return LLMResponse(text=result.text.strip(), used_live_model=True,
                                    model_name=self.model_name)
            except Exception as e:
                # network/API failure -> fall through to offline template below,
                # rather than surfacing a raw exception to the customer
                pass

        return LLMResponse(
            text=self._offline_template_response(query, context, category),
            used_live_model=False,
            model_name="offline-template-fallback",
        )

    @staticmethod
    def _offline_template_response(query: str, context: str, category: str) -> str:
        """Deterministic, context-grounded fallback used when no live Gemini
        call is available. Extracts the best-matching answer directly from
        the retrieved context rather than fabricating one."""
        if not context:
            return (
                "I don't have specific documentation covering that yet. "
                "I've logged this so our team can follow up, or you can "
                "reach a human agent directly."
            )

        # pull the first Q/A block whose question shares the most words
        # with the customer's query -- a simple, dependency-free relevance
        # heuristic for the offline path
        blocks = [b.strip() for b in context.split("---") if b.strip()]
        query_words = set(re.findall(r"[a-z]+", query.lower()))

        def overlap(block: str) -> int:
            q_line = block.split("\n")[0].lower()
            return len(query_words & set(re.findall(r"[a-z]+", q_line)))

        best = max(blocks, key=overlap) if blocks else context
        answer_match = re.search(r"A:\s*(.+)", best, re.DOTALL)
        answer = answer_match.group(1).strip() if answer_match else best.strip()
        answer = answer.split("\n\n")[0].strip()

        return f"{answer}\n\n(If this doesn't fully answer your question, I can connect you with a human agent.)"


if __name__ == "__main__":
    from rag_system import RAGSystem

    rag = RAGSystem()
    client = GeminiClient()  # no key set in this sandbox -> offline path
    query = "why was I charged twice"
    context = rag.retrieve_context_string(query, category_filter="billing")
    response = client.generate(query, context, category="billing")
    print(f"live_model={response.used_live_model} model={response.model_name}")
    print(f"\n{response.text}")
