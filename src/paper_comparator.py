from src.rag_pipeline import initialize_llm


def _format_content(content):
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                parts.append(part.get("text", ""))
            else:
                parts.append(str(part))
        return "".join(parts).strip()
    return str(content).strip()


def _build_document_text(pages, max_chars=8000):
    parts = []
    total = 0
    for page in pages:
        text = (page.get("text") or "").strip()
        if not text:
            continue
        entry = f"Page {page.get('page_number', '?')}: {text}"
        if total + len(entry) > max_chars:
            remaining = max_chars - total
            if remaining > 0:
                parts.append(entry[:remaining])
            break
        parts.append(entry)
        total += len(entry)
    return "\n\n".join(parts).strip()


def compare_research_papers(documents):
    """
    documents: list of {"document_name": str, "pages": [{"page_number": int, "text": str}, ...]}
    Returns a markdown comparison report.
    """
    if not documents:
        return "No documents provided for comparison."
    if len(documents) < 2:
        return "Please upload at least 2 research papers to compare."

    llm = initialize_llm()

    prepared = []
    for doc in documents:
        name = doc.get("document_name", "Unknown Document")
        pages = doc.get("pages", [])
        text = _build_document_text(pages, max_chars=8000)
        if not text:
            text = "No readable content available."
        prepared.append({"document_name": name, "text": text})

    doc_blocks = []
    for i, doc in enumerate(prepared, start=1):
        doc_blocks.append(
            f"### Document {i}: {doc['document_name']}\n{doc['text']}"
        )
    combined = "\n\n".join(doc_blocks)

    prompt = f"""You are an expert research analyst.
Compare the following research papers using ONLY the provided content.
Do not invent details. If information is not available for a paper, write "Not available in provided content".

Return the result in this exact structure:

## Paper Comparison
Provide a markdown table comparing the papers across these criteria (use the document names as columns):
- Main Topic / Focus
- Problem Statement
- Approach / Methodology
- Key Techniques / Models
- Key Findings / Results
- Limitations
- Future Scope

## Similarities
- Bullet points of key similarities.

## Differences
- Bullet points of key differences.

## Overall Observation
A short paragraph summarizing how the papers relate.

Research papers:
{combined}
"""
    response = llm.invoke(prompt)
    return _format_content(response.content)
