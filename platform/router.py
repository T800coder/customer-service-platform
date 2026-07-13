"""
router.py
==========
Classifies an incoming customer inquiry into one of the platform's
handled categories, so it can be automatically routed to the right
specialized handler (see handlers.py) instead of a single generic
catch-all responder.

Implementation: a lightweight TF-IDF + cosine-similarity classifier
trained on a small set of labeled example phrases per category. This is
intentionally simple and dependency-free (no model download needed) while
still being a genuine trained classifier rather than hardcoded keyword
matching -- it generalizes to phrasings that don't share exact keywords
with the training examples, which plain `if "refund" in text` rules can't.
"""

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


CATEGORIES = ["billing", "technical", "account", "feature_request", "general"]

_TRAINING_EXAMPLES = {
    "billing": [
        "I was charged twice this month",
        "how do I update my credit card",
        "I need a refund for my last payment",
        "can I get an invoice for my subscription",
        "why is my bill higher than usual",
        "how do I downgrade my plan",
        "my payment failed",
        "cancel my subscription and refund me",
    ],
    "technical": [
        "the app keeps crashing",
        "I can't upload my file",
        "the page won't load, it's blank",
        "I'm getting a 429 error from the API",
        "the website is really slow today",
        "I got a session expired error",
        "the mobile app won't open",
        "getting an error message when I try to log in",
    ],
    "account": [
        "how do I change my email address",
        "I want to delete my account",
        "I'm locked out and can't reset my password",
        "how do I transfer ownership of my workspace",
        "can I merge two of my accounts",
        "I forgot my password",
        "how do I change my username",
    ],
    "feature_request": [
        "it would be great if you added dark mode",
        "can you please add support for exporting to excel",
        "I wish there was a way to schedule messages",
        "please consider adding a calendar integration",
        "would love to see keyboard shortcuts",
        "can you build an android widget",
        "feature request: bulk delete option",
    ],
    "general": [
        "what are your business hours",
        "how do I contact a human",
        "do you have an enterprise plan",
        "what is included in the free tier",
        "where can I read your privacy policy",
        "thank you for your help",
    ],
}


@dataclass
class RoutingResult:
    category: str
    confidence: float
    all_scores: dict


class InquiryRouter:
    def __init__(self):
        labels, texts = [], []
        for cat, examples in _TRAINING_EXAMPLES.items():
            for ex in examples:
                labels.append(cat)
                texts.append(ex)
        self._labels = labels
        self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self._train_matrix = self._vectorizer.fit_transform(texts)

    def classify(self, inquiry: str) -> RoutingResult:
        query_vec = self._vectorizer.transform([inquiry])
        sims = cosine_similarity(query_vec, self._train_matrix)[0]

        category_scores = {c: 0.0 for c in CATEGORIES}
        category_counts = {c: 0 for c in CATEGORIES}
        for label, sim in zip(self._labels, sims):
            category_scores[label] += sim
            category_counts[label] += 1
        for c in CATEGORIES:
            if category_counts[c] > 0:
                category_scores[c] /= category_counts[c]

        best_category = max(category_scores, key=category_scores.get)
        best_score = category_scores[best_category]

        # if nothing matches meaningfully, route to general rather than
        # forcing a low-confidence guess into a specialized handler
        if best_score < 0.05:
            best_category = "general"

        return RoutingResult(category=best_category, confidence=float(best_score),
                              all_scores=category_scores)


if __name__ == "__main__":
    router = InquiryRouter()
    test_inquiries = [
        "I got billed twice for my subscription this month",
        "the app crashes every time I open it",
        "please add a dark mode option, it would help a lot",
        "I can't log into my account, forgot my password",
        "do you offer student discounts",
    ]
    for inq in test_inquiries:
        result = router.classify(inq)
        print(f"{inq!r}\n  -> {result.category} (confidence={result.confidence:.3f})")
