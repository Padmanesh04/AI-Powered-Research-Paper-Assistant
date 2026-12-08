import json
import os
import time

from src.rag_pipeline import get_rag_response, initialize_llm, _format_content


DEFAULT_DATASET_PATH = os.path.join("evaluation", "evaluation_dataset.json")


def load_evaluation_dataset(dataset_path=DEFAULT_DATASET_PATH):
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Evaluation dataset not found: {dataset_path}")
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Evaluation dataset must be a JSON list.")
    cleaned = []
    for item in data:
        if not isinstance(item, dict):
            continue
        question = (item.get("question") or "").strip()
        if not question:
            continue
        cleaned.append(
            {
                "question": question,
                "expected_answer": (item.get("expected_answer") or "").strip(),
                "expected_source": (item.get("expected_source") or "").strip(),
            }
        )
    return cleaned


def _clamp_score(value):
    try:
        score = float(value)
    except Exception:
        return 0.0
    return max(0.0, min(100.0, score))


def _parse_json_object(text):
    text = (text or "").strip()
    if not text:
        return None
    # try direct JSON
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    # try to extract first JSON object
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None


def _llm_judge(llm, prompt):
    try:
        response = llm.invoke(prompt)
        text = _format_content(response.content)
        obj = _parse_json_object(text)
        if not obj:
            return {
                "score": 0.0,
                "reason": f"Could not parse evaluator response: {text[:200]}",
            }
        return {
            "score": _clamp_score(obj.get("score", 0)),
            "reason": str(obj.get("reason", "")).strip() or "No reason provided.",
        }
    except Exception as e:
        return {"score": 0.0, "reason": f"Evaluation error: {e}"}


def _format_sources_for_eval(sources, max_chars=4000):
    if not sources:
        return "No retrieved context."
    parts = []
    total = 0
    for s in sources:
        block = (
            f"[Document: {s.get('document_name', 'Unknown')} | Page: {s.get('page_number', '?')}]\n"
            f"{s.get('content', '')}"
        )
        if total + len(block) > max_chars:
            remaining = max_chars - total
            if remaining > 0:
                parts.append(block[:remaining])
            break
        parts.append(block)
        total += len(block)
    return "\n\n".join(parts)


def evaluate_answer_relevance(llm, question, answer):
    prompt = f"""You are an impartial evaluator for a RAG system.
Score ANSWER RELEVANCE: how well the answer addresses the user's question.

Question:
{question}

Answer:
{answer}

Scoring guide (0-100):
- 90-100: Fully addresses the question.
- 70-89: Mostly addresses the question with minor omissions.
- 40-69: Partially addresses the question.
- 1-39: Barely addresses the question.
- 0: Irrelevant, empty, or refuses without justification.

Return ONLY JSON: {{"score": <number 0-100>, "reason": "<short reason>"}}"""
    return _llm_judge(llm, prompt)


def evaluate_faithfulness(llm, question, answer, sources):
    context = _format_sources_for_eval(sources)
    prompt = f"""You are an impartial evaluator for a RAG system.
Score FAITHFULNESS: is the answer supported by the retrieved context (no hallucinations)?

Question:
{question}

Retrieved Context:
{context}

Answer:
{answer}

Scoring guide (0-100):
- 90-100: Fully supported by context; no unsupported claims.
- 70-89: Mostly supported; minor unsupported details.
- 40-69: Mixed; some claims unsupported.
- 1-39: Mostly unsupported/hallucinated.
- 0: Completely unsupported or contradicts context.

If the answer correctly says information is not in the context, score highly for faithfulness.
Return ONLY JSON: {{"score": <number 0-100>, "reason": "<short reason>"}}"""
    return _llm_judge(llm, prompt)


def evaluate_context_relevance(llm, question, sources):
    context = _format_sources_for_eval(sources)
    prompt = f"""You are an impartial evaluator for a RAG system.
Score CONTEXT RELEVANCE: how relevant the retrieved context is to the question.

Question:
{question}

Retrieved Context:
{context}

Scoring guide (0-100):
- 90-100: Context directly contains information needed to answer.
- 70-89: Mostly relevant with some noise.
- 40-69: Partially relevant.
- 1-39: Mostly irrelevant.
- 0: No relevant context retrieved.

Return ONLY JSON: {{"score": <number 0-100>, "reason": "<short reason>"}}"""
    return _llm_judge(llm, prompt)


def evaluate_answer_correctness(llm, question, expected_answer, answer):
    prompt = f"""You are an impartial evaluator for a RAG system.
Score ANSWER CORRECTNESS: how well the generated answer matches the expected answer.
This is an automated LLM-based evaluation, not objective human-verified ground truth.

Question:
{question}

Expected Answer:
{expected_answer}

Generated Answer:
{answer}

Scoring guide (0-100):
- 90-100: Matches expected meaning; may be phrased differently.
- 70-89: Mostly correct with minor omissions/differences.
- 40-69: Partially correct.
- 1-39: Mostly incorrect.
- 0: Incorrect, empty, or unrelated.

Return ONLY JSON: {{"score": <number 0-100>, "reason": "<short reason>"}}"""
    return _llm_judge(llm, prompt)


def _source_found(expected_source, sources):
    if not expected_source:
        return None
    expected = expected_source.strip().lower()
    for s in sources or []:
        name = str(s.get("document_name", "")).strip().lower()
        if not name:
            continue
        if name == expected or expected in name or name in expected:
            return True
    return False


def evaluate_single_question(question_item, vector_index, chunks, llm, k=3):
    question = question_item.get("question", "").strip()
    expected_answer = question_item.get("expected_answer", "").strip()
    expected_source = question_item.get("expected_source", "").strip()

    result_row = {
        "question": question,
        "expected_answer": expected_answer,
        "expected_source": expected_source,
        "generated_answer": "",
        "sources": [],
        "contextual_question": "",
        "response_time_seconds": None,
        "source_found": _source_found(expected_source, []),
        "scores": {},
        "error": None,
    }

    if not question:
        result_row["error"] = "Missing question."
        return result_row

    start = time.perf_counter()
    try:
        rag_result = get_rag_response(
            question=question,
            vector_index=vector_index,
            chunks=chunks,
            llm=llm,
            k=k,
            chat_history="",
        )
    except Exception as e:
        result_row["response_time_seconds"] = round(time.perf_counter() - start, 3)
        result_row["error"] = f"RAG error: {e}"
        result_row["generated_answer"] = ""
        result_row["sources"] = []
        result_row["source_found"] = _source_found(expected_source, [])
        result_row["scores"] = {
            "answer_relevance": {"score": 0.0, "reason": "RAG failed."},
            "faithfulness": {"score": 0.0, "reason": "RAG failed."},
            "context_relevance": {"score": 0.0, "reason": "RAG failed."},
            "answer_correctness": {"score": 0.0, "reason": "RAG failed."},
        }
        return result_row

    elapsed = round(time.perf_counter() - start, 3)
    answer = (rag_result.get("answer") or "").strip()
    sources = rag_result.get("sources") or []

    result_row["generated_answer"] = answer
    result_row["sources"] = sources
    result_row["contextual_question"] = rag_result.get("contextual_question", "")
    result_row["response_time_seconds"] = elapsed
    result_row["source_found"] = _source_found(expected_source, sources)

    # Automated LLM-based evaluations
    result_row["scores"]["answer_relevance"] = evaluate_answer_relevance(llm, question, answer)
    result_row["scores"]["faithfulness"] = evaluate_faithfulness(llm, question, answer, sources)
    result_row["scores"]["context_relevance"] = evaluate_context_relevance(llm, question, sources)
    if expected_answer:
        result_row["scores"]["answer_correctness"] = evaluate_answer_correctness(
            llm, question, expected_answer, answer
        )
    else:
        result_row["scores"]["answer_correctness"] = {
            "score": None,
            "reason": "No expected answer provided; correctness not evaluated.",
        }

    return result_row


def _average(values):
    nums = [v for v in values if isinstance(v, (int, float))]
    if not nums:
        return None
    return round(sum(nums) / len(nums), 2)


def evaluate_rag_system(
    vector_index,
    chunks,
    llm=None,
    dataset_path=DEFAULT_DATASET_PATH,
    k=3,
    max_questions=None,
):
    """
    Runs RAG evaluation and returns structured results for UI/reporting.
    """
    if llm is None:
        llm = initialize_llm()

    dataset = load_evaluation_dataset(dataset_path)
    if max_questions is not None:
        dataset = dataset[: max(0, int(max_questions))]

    results = []
    for item in dataset:
        results.append(evaluate_single_question(item, vector_index, chunks, llm, k=k))

    summary = {
        "total_questions": len(results),
        "avg_answer_relevance": _average([r["scores"].get("answer_relevance", {}).get("score") for r in results]),
        "avg_faithfulness": _average([r["scores"].get("faithfulness", {}).get("score") for r in results]),
        "avg_context_relevance": _average([r["scores"].get("context_relevance", {}).get("score") for r in results]),
        "avg_answer_correctness": _average([r["scores"].get("answer_correctness", {}).get("score") for r in results]),
        "avg_response_time_seconds": _average([r.get("response_time_seconds") for r in results]),
        "source_hit_rate_percent": None,
    }

    source_checks = [r["source_found"] for r in results if r.get("expected_source")]
    if source_checks:
        summary["source_hit_rate_percent"] = round(
            (sum(1 for x in source_checks if x is True) / len(source_checks)) * 100, 2
        )

    return {
        "summary": summary,
        "results": results,
        "notes": [
            "Answer relevance, faithfulness, context relevance, and correctness scores are automated LLM-based evaluations (0-100), not human-verified ground truth.",
            "Correctness compares generated answers to expected answers in the local evaluation dataset.",
            "Source hit rate is an objective check for whether the expected source document appears in retrieved sources.",
        ],
        "dataset_path": dataset_path,
    }
