import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# ── 1. Load chunks from previous step ──────────────────────────
with open("chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

texts = [c["text"] for c in chunks]
print(f"Total chunks to embed: {len(texts)}")

# ── 2. Load embedding model ─────────────────────────────────────
# This downloads ~90MB model on first run, then caches it
print("\nLoading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# ── 3. Generate embeddings ──────────────────────────────────────
print("Generating embeddings...")
embeddings = model.encode(texts, show_progress_bar=True)
embeddings = np.array(embeddings).astype("float32")
print(f"Embedding shape: {embeddings.shape}")  # (num_chunks, 384)

# ── 4. Store in FAISS vector store ─────────────────────────────
dimension = embeddings.shape[1]             # 384 for MiniLM
index = faiss.IndexFlatL2(dimension)        # L2 distance search
index.add(embeddings)
print(f"\n✅ FAISS index built with {index.ntotal} vectors")

# ── 5. Save index + chunk metadata ─────────────────────────────
faiss.write_index(index, "vector_store.index")

with open("chunk_metadata.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False, indent=2)

print("✅ Saved → vector_store.index")
print("✅ Saved → chunk_metadata.json")