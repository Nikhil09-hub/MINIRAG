import fitz  # this is PyMuPDF
import json

def extract_text_from_pdf(pdf_path: str) -> list:
    pages_data = []

    doc = fitz.open(pdf_path)
    print(f"Total pages found: {len(doc)}")

    for i, page in enumerate(doc):
        text = page.get_text()
        if text.strip():  # skip blank pages
            pages_data.append({
                "page": i + 1,
                "text": text.strip()
            })
            print(f"  ✅ Page {i+1}: extracted {len(text)} characters")
        else:
            print(f"  ⚠️  Page {i+1}: no text found")

    doc.close()
    return pages_data


if __name__ == "__main__":
    pdf_path = "data/sample.pdf"   # 👈 change to your PDF path

    pages = extract_text_from_pdf(pdf_path)

    with open("extracted_text.json", "w", encoding="utf-8") as f:
        json.dump(pages, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Done! Extracted {len(pages)} pages → saved to extracted_text.json")
    print("\n--- Preview of Page 1 ---")
    if pages:
        print(pages[0]["text"][:300])