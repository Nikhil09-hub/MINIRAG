import json
from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_pages(pages_data: list[dict], chunk_size=500, chunk_overlap=50) -> list[dict]:
    """
    Takes extracted pages and splits them into smaller chunks.
    Each chunk keeps track of which page it came from.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " "]
    )

    all_chunks = []
    chunk_id = 0

    for page in pages_data:
        page_num = page["page"]
        text = page["text"]

        # Split this page's text into chunks
        chunks = splitter.split_text(text)

        for chunk in chunks:
            all_chunks.append({
                "chunk_id": chunk_id,
                "page": page_num,
                "text": chunk
            })
            chunk_id += 1

    return all_chunks


if __name__ == "__main__":
    # Load extracted text from step 1
    with open("extracted_text.json", "r", encoding="utf-8") as f:
        pages = json.load(f)

    chunks = chunk_pages(pages, chunk_size=500, chunk_overlap=50)

    # Save chunks to file for next step (embeddings)
    with open("chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    print(f"✅ Done! Created {len(chunks)} chunks → saved to chunks.json")
    print("\n--- Preview of first 2 chunks ---")
    for c in chunks[:2]:
        print(f"\nChunk {c['chunk_id']} (from page {c['page']}):")
        print(c['text'])
        print("-" * 40)