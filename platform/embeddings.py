"""
embeddings.py
==============
A LangChain-compatible `Embeddings` implementation using TF-IDF instead of
a downloaded neural embedding model.

WHY: This sandbox has no network access to HuggingFace Hub (or any model
host), so a pretrained sentence-transformer can't be downloaded. TF-IDF
requires no network access at all -- it's fit directly on the knowledge
base corpus at startup -- so it keeps the LangChain + Chroma integration
itself fully genuine (real `Embeddings` subclass, real Chroma vector
store, real similarity search) while only swapping out *which* embedding
function produces the vectors. In a networked deployment, this class can
be replaced with `HuggingFaceEmbeddings` or a Gemini embedding call
without touching any other file, since both implement the same interface.
"""

from typing import List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from langchain_core.embeddings import Embeddings


class TfidfEmbeddings(Embeddings):
    def __init__(self, corpus: List[str], max_features: int = 4096):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features, stop_words="english", ngram_range=(1, 2)
        )
        self.vectorizer.fit(corpus)
        self._dim = len(self.vectorizer.get_feature_names_out())

    def _to_dense(self, sparse_matrix) -> List[List[float]]:
        dense = sparse_matrix.toarray().astype(np.float32)
        return dense.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._to_dense(self.vectorizer.transform(texts))

    def embed_query(self, text: str) -> List[float]:
        return self._to_dense(self.vectorizer.transform([text]))[0]

    @property
    def dimension(self) -> int:
        return self._dim
