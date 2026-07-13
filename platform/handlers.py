"""
handlers.py
============
One specialized handler per inquiry category. They share the same RAG +
LLM machinery, but differ in retrieval scope, prompt framing, and
side-effects (only feature requests get logged; billing/account get an
extra escalation notice; general queries skip RAG filtering entirely).
Keeping these as separate handler functions -- rather than one big
if/elif block -- is what makes each category's behavior easy to extend
independently later.
"""

import uuid
from dataclasses import dataclass, field
from typing import Optional

from rag_system import RAGSystem
from llm_client import GeminiClient
from router import RoutingResult
from logging_utils import log_feature_request


@dataclass
class HandlerResult:
    inquiry_id: str
    category: str
    response_text: str
    used_live_model: bool
    sources: list = field(default_factory=list)
    logged: bool = False
    escalation_suggested: bool = False


class HandlerRegistry:
    def __init__(self, rag: RAGSystem, llm: GeminiClient):
        self.rag = rag
        self.llm = llm

    def handle(self, inquiry_text: str, routing: RoutingResult) -> HandlerResult:
        inquiry_id = str(uuid.uuid4())[:8]
        handler = getattr(self, f"_handle_{routing.category}", self._handle_general)
        return handler(inquiry_id, inquiry_text, routing)

    # -- billing: grounded answer + automatic escalation flag for refund-y language
    def _handle_billing(self, inquiry_id, text, routing) -> HandlerResult:
        context = self.rag.retrieve_context_string(text, category_filter="billing")
        response = self.llm.generate(text, context, category="billing")
        escalate = any(w in text.lower() for w in ["refund", "dispute", "chargeback", "cancel"])
        return HandlerResult(
            inquiry_id=inquiry_id, category="billing", response_text=response.text,
            used_live_model=response.used_live_model,
            sources=[d.metadata for d in self.rag.retrieve(text, category_filter="billing")],
            escalation_suggested=escalate,
        )

    # -- technical: grounded answer, no escalation flag (self-serve by design)
    def _handle_technical(self, inquiry_id, text, routing) -> HandlerResult:
        context = self.rag.retrieve_context_string(text, category_filter="technical")
        response = self.llm.generate(text, context, category="technical")
        return HandlerResult(
            inquiry_id=inquiry_id, category="technical", response_text=response.text,
            used_live_model=response.used_live_model,
            sources=[d.metadata for d in self.rag.retrieve(text, category_filter="technical")],
        )

    # -- account: grounded answer + escalation flag for security-sensitive requests
    def _handle_account(self, inquiry_id, text, routing) -> HandlerResult:
        context = self.rag.retrieve_context_string(text, category_filter="account")
        response = self.llm.generate(text, context, category="account")
        escalate = any(w in text.lower() for w in ["locked out", "2fa", "merge", "hacked", "delete"])
        return HandlerResult(
            inquiry_id=inquiry_id, category="account", response_text=response.text,
            used_live_model=response.used_live_model,
            sources=[d.metadata for d in self.rag.retrieve(text, category_filter="account")],
            escalation_suggested=escalate,
        )

    # -- feature_request: NOT answered from the support KB (there's no doc for
    # a feature that doesn't exist yet) -- instead acknowledged, tagged, and
    # automatically logged for the product team, per the "automated logging
    # for feature requests" resume bullet
    def _handle_feature_request(self, inquiry_id, text, routing) -> HandlerResult:
        log_row = log_feature_request(inquiry_id, text, routing.confidence)
        tags = log_row["extracted_tags"].replace(";", ", ")
        response_text = (
            "Thanks for the suggestion! I've logged this as a feature request "
            f"(tags: {tags}) so our product team can review it. We can't "
            "promise a timeline, but requests like this directly inform our roadmap."
        )
        return HandlerResult(
            inquiry_id=inquiry_id, category="feature_request", response_text=response_text,
            used_live_model=False, logged=True,
        )

    # -- general: no category filter on retrieval (search everything), lower-stakes
    def _handle_general(self, inquiry_id, text, routing) -> HandlerResult:
        context = self.rag.retrieve_context_string(text)
        response = self.llm.generate(text, context, category="general")
        return HandlerResult(
            inquiry_id=inquiry_id, category="general", response_text=response.text,
            used_live_model=response.used_live_model,
            sources=[d.metadata for d in self.rag.retrieve(text)],
        )


if __name__ == "__main__":
    from router import InquiryRouter

    router = InquiryRouter()
    rag = RAGSystem()
    llm = GeminiClient()
    registry = HandlerRegistry(rag, llm)

    for text in [
        "I was charged twice this month, can I get a refund",
        "please add dark mode, it would help a lot",
        "the app crashes on startup",
    ]:
        routing = router.classify(text)
        result = registry.handle(text, routing)
        print(f"\n[{result.category}] escalate={result.escalation_suggested} logged={result.logged}")
        print(f"  {result.response_text}")
