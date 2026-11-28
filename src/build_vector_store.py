"""Embed every corpus element (one sentence or table row) and save a FAISS index.

Elements are already sentence/row sized, so there is no chunking step: chunking would
break the link between a retrieved item and FinQA's gold evidence keys.

Run:  python scripts/build_vector_store.py
"""
import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_PATH = BASE_DIR / "data" / "processed" / "corpus.jsonl"
VECTOR_STORE_PATH = BASE_DIR / "data" / "vector_store"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 2000


def load_elements():
    documents = []
    with open(CORPUS_PATH, "r", encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            documents.append(Document(page_content=item["text"], metadata=item["metadata"]))
    print(f"Loaded {len(documents)} elements")
    return documents


def length_report(documents):
    words = [len(d.page_content.split()) for d in documents]
    long_ones = sum(w > 180 for w in words)
    print(f"Element length in words: mean {sum(words) / len(words):.1f}, max {max(words)}; "
          f"{long_ones} elements over 180 words may be truncated by the embedding model")


def create_embeddings():
    # normalize_embeddings makes L2 search equivalent to cosine similarity.
    # If show_progress is not accepted by your langchain-huggingface version, remove it.
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        encode_kwargs={"batch_size": 32, "normalize_embeddings": True},
        show_progress=True,
    )


def build_vector_store(documents, embeddings):
    vector_store = None
    total = (len(documents) + BATCH_SIZE - 1) // BATCH_SIZE
    for i in range(0, len(documents), BATCH_SIZE):
        batch = documents[i:i + BATCH_SIZE]
        print(f"\nBatch {i // BATCH_SIZE + 1}/{total} ({len(batch)} elements)")
        if vector_store is None:
            vector_store = FAISS.from_documents(batch, embeddings)
        else:
            vector_store.add_documents(batch)
    VECTOR_STORE_PATH.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(VECTOR_STORE_PATH))
    print(f"\nSaved {vector_store.index.ntotal} vectors to {VECTOR_STORE_PATH}")
    return vector_store


if __name__ == "__main__":
    docs = load_elements()
    length_report(docs)
    build_vector_store(docs, create_embeddings())