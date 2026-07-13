"""
rag_system.py
==============
Retrieval-Augmented Generation pipeline built on LangChain + Chroma.

Loads the knowledge base, splits it into retrievable chunks, embeds them
(see embeddings.py), stores them in a Chroma vector store, and exposes a
`retrieve()` method that returns the top-k most relevant chunks for a
given customer query -- the context that gets stitched into the LLM
prompt so responses are grounded in real support documentation rather
than the model's raw knowledge.
"""

import glob
import os
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from embeddings import TfidfEmbeddings

KB_DIR = os.path.join(os.path.dirname(__file__), "knowledge_base")
PERSIST_DIR = os.path.join(os.path.dirname(__file__), ".chroma_store")


def _load_knowledge_base(kb_dir: str = KB_DIR) -> List[Document]:
    docs = []
    for path in sorted(glob.glob(os.path.join(kb_dir, "*.txt"))):
        category = os.path.splitext(os.path.basename(path))[0]
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        # split on Q/A pairs so each retrieved chunk is one coherent
        # question-answer unit rather than an arbitrary character slice
        entries = [e.strip() for e in text.split("\n\nQ:") if e.strip()]
        for i, entry in enumerate(entries):
            content = entry if entry.startswith("Q:") else "Q:" + entry
            docs.append(Document(page_content=content, metadata={"category": category, "chunk": i}))
    return docs


class RAGSystem:
    def __init__(self, kb_dir: str = KB_DIR, k: int = 3, chunk_size: int = 400,
                 chunk_overlap: int = 40, persist: bool = False):
        raw_docs = _load_knowledge_base(kb_dir)
        if not raw_docs:
            raise RuntimeError(f"No knowledge base documents found in {kb_dir}")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        self.docs = splitter.split_documents(raw_docs)

        corpus = [d.page_content for d in self.docs]
        self.embeddings = TfidfEmbeddings(corpus)

        self.vectorstore = Chroma.from_documents(
            documents=self.docs,
            embedding=self.embeddings,
            collection_name="customer_service_kb",
            persist_directory=PERSIST_DIR if persist else None,
        )
        self.k = k

    def retrieve(self, query: str, category_filter: str = None, k: int = None) -> List[Document]:
        k = k or self.k
        search_kwargs = {"k": k}
        if category_filter:
            search_kwargs["filter"] = {"category": category_filter}
        retriever = self.vectorstore.as_retriever(search_kwargs=search_kwargs)
        return retriever.invoke(query)

    def retrieve_context_string(self, query: str, category_filter: str = None, k: int = None) -> str:
        results = self.retrieve(query, category_filter=category_filter, k=k)
        if not results:
            return ""
        return "\n\n---\n\n".join(d.page_content for d in results)


if __name__ == "__main__":
    rag = RAGSystem()
    print(f"Indexed {len(rag.docs)} chunks across "
          f"{len(set(d.metadata['category'] for d in rag.docs))} categories")

    for query in [
        "why do I have two charges on my card",
        "the app is stuck on a blank screen",
        "how do I delete my account",
    ]:
        print(f"\nQuery: {query!r}")
        for doc in rag.retrieve(query, k=2):
            print(f"  [{doc.metadata['category']}] {doc.page_content[:90]}...")
