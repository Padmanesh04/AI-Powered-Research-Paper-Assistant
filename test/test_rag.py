from src.pdf_loader import extract_text_from_pdf
from src.text_splitter import split_text_into_chunks
from src.rag_pipeline import (
    build_rag_pipeline,
    ask_question,
)

# Step 1: Load PDF
pdf_path = "documents/research.pdf"
pages = extract_text_from_pdf(pdf_path)
print("Total Pages:", len(pages))

# Step 2: Create chunks
chunks = split_text_into_chunks(pages)
print("Total Chunks:", len(chunks))

# Step 3: Build RAG
vector_index, llm = build_rag_pipeline(chunks)
print("\nRAG Pipeline Initialized Successfully!")

# Step 4: Ask question
while True:
    question = input("\nAsk a question (type exit to stop): ")
    if question.lower() == "exit":
        break
    ask_question(question, vector_index, chunks, llm)
