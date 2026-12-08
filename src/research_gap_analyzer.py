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


def _normalize_documents(documents):
    """Accept dict {name: pages} or list of {"document_name": ..., "pages": ...}."""
    if isinstance(documents, dict):
        return list(documents.items())
    normalized = []
    for doc in documents:
        name = doc.get("document_name", "Unknown Document")
        pages = doc.get("pages", [])
        normalized.append((name, pages))
    return normalized


def identify_research_gaps(documents):
    items = _normalize_documents(documents) if documents else []
    if not items:
        return "No research papers provided."
    if len(items) < 2:
        return "Please provide at least 2 research papers for research gap analysis."

    llm = initialize_llm()

    document_context = []
    for document_name, pages in items:
        text = "\n\n".join(
            [
                f"Page {page.get('page_number', '?')}:\n{page.get('text', '')}"
                for page in pages
                if (page.get("text") or "").strip()
            ]
        ).strip()
        if not text:
            text = "No readable content available."
        document_context.append(
            f"""DOCUMENT: {document_name}
CONTENT:
{text[:15000]}"""
        )

    combined_context = "\n\n".join(document_context)

    prompt = f"""You are an expert academic research analyst.
Analyze the following research papers and identify potential research gaps based ONLY on the provided content.
Do not invent facts, citations, or claims not supported by the content.
These are hypotheses based only on the uploaded papers, not proof that no previous research exists.

For each point, include supporting evidence with the document name and page number when available.
If information is not available, clearly state "Not available in provided content."

Return the analysis in this exact structure:

## 1. Common Research Problems
- ...

## 2. Existing Research Limitations
- ...

## 3. Potential Research Gaps
- ...

## 4. Missing Research Areas
- ...

## 5. Future Research Opportunities
- ...

## 6. Supporting Evidence
- Bullet points citing document name and page number for key observations.

Research papers:
{combined_context}
"""
    response = llm.invoke(prompt)
    return _format_content(response.content)
