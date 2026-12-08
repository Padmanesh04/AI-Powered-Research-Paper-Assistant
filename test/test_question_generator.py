from src.question_generator import generate_followup_questions

question = "What is Retrieval-Augmented Generation?"
answer = """Retrieval-Augmented Generation combines information retrieval
with a large language model to generate answers grounded in
external documents."""
source_chunks = [
    {
        "text": """
        Retrieval augmented generation combines a retriever
        with a large language model to answer questions
        grounded in provided source documents.
        """
    }
]

questions = generate_followup_questions(
    question,
    answer,
    source_chunks)

print("\nGenerated Follow-up Questions:\n")
for i, q in enumerate(questions, 1):
    print(f"{i}. {q}")
