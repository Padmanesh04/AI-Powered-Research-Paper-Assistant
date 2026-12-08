from src.pdf_loader import extract_text_from_pdf
from src.text_splitter import split_text_into_chunks

pdf_path = "documents/research.pdf"

pages = extract_text_from_pdf(pdf_path)
print("Total Pages:", len(pages))

chunks = split_text_into_chunks(pages)
print("Total Chunks:", len(chunks))

if chunks:
    print("\nFirst Chunk:")
    print(chunks[0]["text"])
    print("\nPage Number:")
    print(chunks[0]["page_number"])
