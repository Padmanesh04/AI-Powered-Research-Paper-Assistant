import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from src.embeddings import generate_embeddings
from src.vector_store import create_vector_store, search_similar_chunks

load_dotenv()


def initialize_llm():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Google API key not found!")

    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0,
    )
    return llm


def build_rag_pipeline(chunks):
    texts = [chunk["text"] for chunk in chunks]
    embeddings = generate_embeddings(texts)
    vector_index = create_vector_store(embeddings)
    llm = initialize_llm()
    return vector_index, llm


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


def rewrite_question_with_history(question, chat_history, llm):
    if not chat_history:
        return question

    prompt = f"""You are a question contextualization assistant.
Your task is to rewrite the latest user question
as a standalone question using conversation history.

CONVERSATION HISTORY:
{chat_history}

LATEST USER QUESTION:
{question}

RULES:
1. Resolve references such as it, its, they, and them.
2. Understand the topic from previous conversations.
3. Preserve the original meaning.
4. Do not answer the question.
5. If the question is already independent, return it unchanged.
6. Return ONLY the rewritten question.

Standalone question:"""

    response = llm.invoke(prompt)
    rewritten = _format_content(response.content).strip()
    return rewritten or question


def get_rag_response(
    question,
    vector_index,
    chunks,
    llm,
    k=3,
    chat_history=""):
    # Step 1: Understand conversation context
    contextual_question = rewrite_question_with_history(
        question,
        chat_history,
        llm
    )

    # Step 2: Generate embedding
    query_embedding = generate_embeddings(
        [contextual_question]
    )[0]

    # Step 3: Retrieve relevant chunks
    relevant_chunks = search_similar_chunks(
        vector_index,
        query_embedding,
        chunks,
        k=k
    )

    if not relevant_chunks:
        return {
            "answer": (
                "I don't have sufficient information in the "
                "provided document to answer this question."
            ),
            "sources": [],
            "contextual_question": contextual_question,
        }

    context_blocks = []
    for chunk in relevant_chunks:
        context_blocks.append(
            f"[Document: {chunk.get('document_name', 'Unknown')} | Page {chunk['page_number']}]\n{chunk['text']}"
        )
    context = "\n\n".join(context_blocks)

    prompt = f"""You are an AI Research Paper Assistant.

Use the provided research paper context
to answer the user's question.

Previous Conversation:
{chat_history if chat_history else "No previous conversation."}

Retrieved Research Paper Context:
{context}

Current User Question:
{question}

Instructions:
1. Understand the current question using previous conversation.
2. Use retrieved PDF context as the primary source.
3. Do not invent information.
4. If the answer is unavailable in the PDFs, clearly mention that.
5. Maintain conversational continuity.
6. Provide a clear, grounded answer."""

    response = llm.invoke(prompt)
    answer = _format_content(response.content)

    sources = []
    for chunk in relevant_chunks:
        preview = " ".join(chunk["text"].split())
        if len(preview) > 500:
            preview = preview[:500] + "..."
        sources.append(
            {
                "document_name": chunk.get("document_name", "Unknown"),
                "page_number": chunk["page_number"],
                "content": preview,
            }
        )

    return {"answer": answer, "sources": sources, "contextual_question": contextual_question}


def ask_question(question, vector_index, chunks, llm, k=3, chat_history=""):
    result = get_rag_response(question, vector_index, chunks, llm, k=k, chat_history=chat_history)

    print("\nAI ANSWER:")
    print(result["answer"])

    print("\nSOURCE REFERENCES:")
    if not result["sources"]:
        print("No relevant sources found.")
        return result

    for source in result["sources"]:
        print(f"\nDocument: {source['document_name']}")
        print(f"Page: {source['page_number']}")
        print(f"Content: {source['content']}")
    return result
