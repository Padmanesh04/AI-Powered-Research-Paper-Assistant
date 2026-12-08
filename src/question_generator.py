import json
import re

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


def _extract_chunk_text(chunk):
    if isinstance(chunk, dict):
        return (chunk.get("text") or chunk.get("content") or "").strip()
    return str(chunk).strip()


def _parse_questions(text, count):
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    questions = []
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list):
            questions = [str(q).strip() for q in parsed if str(q).strip()]
    except Exception:
        pass

    if not questions:
        # fallback: extract lines/questions
        for line in cleaned.splitlines():
            line = line.strip()
            line = re.sub(r"^[\-\*\d\.\)\s]+", "", line).strip()
            if not line:
                continue
            if "?" in line:
                # take up to question mark
                q = line[: line.rfind("?") + 1].strip()
                if q:
                    questions.append(q)
            elif len(line) > 10:
                questions.append(line)

    # dedupe preserve order
    seen = set()
    unique = []
    for q in questions:
        key = q.lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(q)

    return unique[:count]


def generate_followup_questions(question, answer, source_chunks, count=4):
    if not question or not answer:
        return []

    llm = initialize_llm()

    context_parts = []
    total = 0
    for chunk in (source_chunks or []):
        text = _extract_chunk_text(chunk)
        if not text:
            continue
        if total + len(text) > 6000:
            remaining = 6000 - total
            if remaining > 0:
                context_parts.append(text[:remaining])
            break
        context_parts.append(text)
        total += len(text)
    context = "\n\n".join(context_parts) if context_parts else "No additional context available."

    prompt = f"""You are an academic research assistant.
Generate {count} useful follow-up questions based on the original question, the AI answer, and the research paper context.
Questions should be specific, relevant, and help the user explore the topic deeper.
Return ONLY a JSON array of strings. Example: ["Question 1?", "Question 2?"]

ORIGINAL QUESTION:
{question}

AI ANSWER:
{answer}

RESEARCH PAPER CONTEXT:
{context}
"""
    response = llm.invoke(prompt)
    text = _format_content(response.content)
    return _parse_questions(text, count)
