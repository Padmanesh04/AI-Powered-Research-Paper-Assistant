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


def summarize_document(pages):
    if not pages:
        return "No readable content found in the document."

    llm = initialize_llm()
    full_text = "\n\n".join(
        [f"Page {page['page_number']}:\n{page['text']}" for page in pages]
    )

    # Split large documents into manageable sections
    max_chars = 12000
    text_chunks = [
        full_text[i:i + max_chars] for i in range(0, len(full_text), max_chars)
    ]

    partial_summaries = []
    for index, chunk in enumerate(text_chunks, start=1):
        prompt = f"""You are an expert research paper analyst.
Analyze the following research paper content (part {index} of {len(text_chunks)}).
Extract key information for a research summary. If information is not available, write "Information not available in the provided content."

Include these sections:
## Overview
## Problem Statement
## Methodology
## Key Findings
## Limitations
## Future Scope

Content:
{chunk}

Return a clear structured summary."""
        response = llm.invoke(prompt)
        partial_summaries.append(_format_content(response.content))

    if len(partial_summaries) == 1:
        return partial_summaries[0]

    combined = "\n\n".join(
        [f"Part {i + 1} Summary:\n{summary}" for i, summary in enumerate(partial_summaries)]
    )
    final_prompt = f"""You are an expert research paper analyst.
Combine the partial summaries below into one final structured research paper summary.
Do not invent information. If information is not available, write "Information not available in the provided content."

Use exactly these sections:
## Overview
## Problem Statement
## Methodology
## Key Findings
## Limitations
## Future Scope

Partial summaries:
{combined}

Final structured summary:"""
    response = llm.invoke(final_prompt)
    return _format_content(response.content)
