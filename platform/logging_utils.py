"""
logging_utils.py
==================
Automated, structured logging specifically for feature requests, so
product/eng teams get a running, queryable record of what customers are
asking for, without anyone manually copying inquiries out of a support
inbox.

Each feature request is appended as one row to a CSV log (append-only, so
it's safe under concurrent requests) with a timestamp, the original
inquiry text, the router's confidence in classifying it as a feature
request, and a naive keyword-based tag extraction so requests can be
skimmed/grouped without opening every row.
"""

import csv
import os
import re
from datetime import datetime, timezone
from typing import List


LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
FEATURE_REQUEST_LOG = os.path.join(LOG_DIR, "feature_requests.csv")

_LOG_FIELDS = ["timestamp_utc", "inquiry_id", "raw_text", "routing_confidence", "extracted_tags"]

_STOPWORDS = {
    "a", "an", "the", "please", "can", "you", "it", "would", "be", "great",
    "if", "there", "was", "way", "to", "consider", "adding", "add", "wish",
    "i", "love", "see", "build", "for", "of", "and", "or", "so", "that",
    "this", "we", "us", "our", "is", "in", "on", "with",
}


def _extract_tags(text: str, max_tags: int = 4) -> List[str]:
    words = re.findall(r"[a-zA-Z]+", text.lower())
    candidates = [w for w in words if w not in _STOPWORDS and len(w) > 2]
    seen, tags = set(), []
    for w in candidates:
        if w not in seen:
            seen.add(w)
            tags.append(w)
        if len(tags) >= max_tags:
            break
    return tags


def _ensure_log_exists():
    os.makedirs(LOG_DIR, exist_ok=True)
    if not os.path.exists(FEATURE_REQUEST_LOG):
        with open(FEATURE_REQUEST_LOG, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=_LOG_FIELDS)
            writer.writeheader()


def log_feature_request(inquiry_id: str, raw_text: str, routing_confidence: float) -> dict:
    """Appends one structured row to the feature-request log and returns it."""
    _ensure_log_exists()
    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "inquiry_id": inquiry_id,
        "raw_text": raw_text,
        "routing_confidence": round(routing_confidence, 4),
        "extracted_tags": ";".join(_extract_tags(raw_text)),
    }
    with open(FEATURE_REQUEST_LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_LOG_FIELDS)
        writer.writerow(row)
    return row


def read_feature_requests() -> List[dict]:
    """Reads back all logged feature requests (used by the /feature-requests
    admin endpoint and by tests)."""
    if not os.path.exists(FEATURE_REQUEST_LOG):
        return []
    with open(FEATURE_REQUEST_LOG, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    row = log_feature_request(
        inquiry_id="test-001",
        raw_text="please add a dark mode option, it would help a lot",
        routing_confidence=0.108,
    )
    print("Logged:", row)
    print(f"\nTotal feature requests on file: {len(read_feature_requests())}")
