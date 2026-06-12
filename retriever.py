import json
import os
import time
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

INDEX_PATH = BASE_DIR / "vector_store.index"
METADATA_PATH = BASE_DIR / "chunk_metadata.json"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
GEMINI_MODELS = tuple(
    dict.fromkeys(
        [
            os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            "gemini-2.5-flash-lite",
        ]
    )
)

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY is missing from the .env file.")

client = genai.Client(api_key=api_key)

print("Loading vector store...")
index = faiss.read_index(str(INDEX_PATH))

with METADATA_PATH.open("r", encoding="utf-8") as file:
    chunks = json.load(file)

if index.ntotal != len(chunks):
    raise RuntimeError(
        "The FAISS index and chunk metadata do not match. Run embeder.py again."
    )

print("Loading embedding model...")
model = SentenceTransformer(EMBEDDING_MODEL)


def retrieve(query: str, top_k: int = 3) -> list[dict]:
    """Return the chunks nearest to the query embedding."""
    if not query.strip():
        return []

    result_count = min(top_k, index.ntotal)
    query_embedding = model.encode([query])
    query_embedding = np.asarray(query_embedding, dtype="float32")

    _, indices = index.search(query_embedding, result_count)

    return [
        chunks[index_position]
        for index_position in indices[0]
        if 0 <= index_position < len(chunks)
    ]


def ask(query: str) -> str:
    """Answer a question using context retrieved from the document."""
    retrieved_chunks = retrieve(query, top_k=3)
    if not retrieved_chunks:
        return "I could not retrieve any relevant text from the document."

    context = "\n\n".join(
        f"[Page {chunk['page']}]: {chunk['text']}" for chunk in retrieved_chunks
    )

    prompt = f"""You are a helpful assistant. Answer the question using only the context below.
If the answer is not in the context, say "I don't know based on the document."

Context:
{context}

Question: {query}

Answer:"""

    last_error = None
    for model_name in GEMINI_MODELS:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                return response.text or "Gemini returned an empty response."
            except errors.APIError as error:
                last_error = error
                if error.code not in {429, 500, 502, 503, 504}:
                    raise
                if attempt == 0:
                    time.sleep(2)

    raise RuntimeError(
        "Gemini is temporarily unavailable after retrying available models."
    ) from last_error


if __name__ == "__main__":
    print("\nRAG is ready. Ask questions about your PDF.")
    print("Type 'exit' to quit.\n")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if query.lower() == "exit":
            break
        if not query:
            continue

        try:
            answer = ask(query)
            print(f"\nGemini: {answer}\n")
        except Exception as error:
            print(f"\nUnable to answer: {error}\n")

        print("-" * 50)
