import os
import tempfile

import streamlit as st

from src.conversation_memory import ConversationMemory
from src.document_summarizer import summarize_document
from src.paper_comparator import compare_research_papers
from src.pdf_loader import extract_text_from_pdf
from src.question_generator import generate_followup_questions
from src.rag_evaluator import evaluate_rag_system, load_evaluation_dataset
from src.rag_pipeline import (
    build_rag_pipeline,
    get_rag_response,
    initialize_llm,
)
from src.research_gap_analyzer import identify_research_gaps
from src.text_splitter import split_text_into_chunks
from src.vector_store import (
    save_vector_store,
    load_vector_store,
)

st.set_page_config(
    page_title="Research AI Assistant",
    page_icon="📚",
    layout="wide",
)

st.markdown(
    """
<style>
.main { background-color: #f8fafc; }
.stChatMessage { border-radius: 12px; }
.block-container { padding-top: 2rem; }
.source-box {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.5rem;
}
.small-muted { color: #6b7280; font-size: 0.9rem; }
</style>
""",
    unsafe_allow_html=True,
)


def init_state():
    defaults = {
        "messages": [],
        "vector_index": None,
        "llm": None,
        "chunks": [],
        "processed_files": [],
        "document_summaries": {},
        "comparison_report": "",
        "research_gap_result": None,
        "followup_questions": [],
        "pending_question": None,
        "conversation_memory": ConversationMemory(max_turns=5),
        "evaluation_report": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _save_upload_to_temp(uploaded):
    suffix = os.path.splitext(uploaded.name)[1] or ".pdf"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(uploaded.getbuffer())
    tmp.close()
    return tmp.name


def process_documents(uploaded_files):
    all_chunks = []
    processed_names = []
    for uploaded in uploaded_files:
        tmp_path = _save_upload_to_temp(uploaded)
        try:
            pages = extract_text_from_pdf(
                tmp_path,
                document_name=uploaded.name
            )
            chunks = split_text_into_chunks(pages)
            all_chunks.extend(chunks)
            processed_names.append(uploaded.name)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    if not all_chunks:
        raise ValueError(
            "No readable text found in the uploaded PDF(s)."
        )

    # Build FAISS index using SentenceTransformer
    vector_index, llm = build_rag_pipeline(all_chunks)

    st.session_state.vector_index = vector_index
    st.session_state.llm = llm
    st.session_state.chunks = all_chunks
    st.session_state.processed_files = processed_names

    # Save vector database
    save_vector_store(
        st.session_state.vector_index,
        st.session_state.chunks,
        persist_dir="vector_db"
    )

    st.success("Vector database saved successfully!")

    st.session_state.messages = []
    st.session_state.followup_questions = []
    st.session_state.pending_question = None
    st.session_state.conversation_memory.clear_memory()


def generate_summaries(uploaded_files):
    summaries = {}
    for uploaded in uploaded_files:
        tmp_path = _save_upload_to_temp(uploaded)
        try:
            pages = extract_text_from_pdf(tmp_path, document_name=uploaded.name)
            summary = summarize_document(pages)
            summaries[uploaded.name] = summary
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    st.session_state.document_summaries = summaries


def generate_comparison(uploaded_files):
    documents = []
    for uploaded in uploaded_files:
        tmp_path = _save_upload_to_temp(uploaded)
        try:
            pages = extract_text_from_pdf(tmp_path, document_name=uploaded.name)
            documents.append({"document_name": uploaded.name, "pages": pages})
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    st.session_state.comparison_report = compare_research_papers(documents)


def generate_research_gaps(uploaded_files):
    documents = {}
    for uploaded in uploaded_files:
        tmp_path = _save_upload_to_temp(uploaded)
        try:
            pages = extract_text_from_pdf(tmp_path, document_name=uploaded.name)
            documents[uploaded.name] = pages
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    st.session_state.research_gap_result = identify_research_gaps(documents)


def render_sources(sources):
    if not sources:
        st.caption("No source references.")
        return
    with st.expander("View Sources", expanded=False):
        for i, source in enumerate(sources, start=1):
            st.markdown(f"**Source {i}: {source['document_name']}**")
            st.markdown(f"Page: {source['page_number']}")
            st.markdown("Relevant extracted text:")
            st.code(source["content"])
            st.divider()


init_state()

# Restore previously saved vector database
if "vector_loaded" not in st.session_state:
    st.session_state.vector_loaded = True
    try:
        saved_index, saved_chunks = load_vector_store(
            persist_dir="vector_db"
        )
        if saved_index is not None and saved_chunks:
            st.session_state.vector_index = saved_index
            st.session_state.chunks = saved_chunks
            st.session_state.processed_files = list(
                dict.fromkeys(
                    chunk.get("document_name", "Unknown")
                    for chunk in saved_chunks
                )
            )
            # Initialize Gemini independently (FAISS stores vectors/metadata, not LLM)
            if st.session_state.llm is None:
                st.session_state.llm = initialize_llm()
            st.success(
                "Previously processed documents loaded successfully!"
            )
    except Exception as e:
        st.error(
            f"Could not load saved vector database: {e}"
        )

with st.sidebar:
    st.markdown("## 📚 Research AI Assistant")
    st.caption("Upload research papers and ask grounded questions.")
    st.divider()

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        st.markdown("**Uploaded documents**")
        for f in uploaded_files:
            st.write(f"- {f.name}")

    col1, col2 = st.columns(2)
    with col1:
        process_clicked = st.button("Process Documents", type="primary", use_container_width=True)
    with col2:
        clear_clicked = st.button("🗑️ Clear Chat", use_container_width=True)

    if st.button("📝 Generate Summaries", use_container_width=True):
        if not uploaded_files:
            st.warning("Upload PDF documents first.")
        else:
            with st.spinner("Generating summaries..."):
                try:
                    generate_summaries(uploaded_files)
                    st.success(f"Generated summaries for {len(st.session_state.document_summaries)} document(s).")
                except Exception as e:
                    st.error(f"Failed to generate summaries: {e}")

    if st.button("📊 Compare Papers", use_container_width=True):
        if not uploaded_files or len(uploaded_files) < 2:
            st.warning("Upload at least 2 PDF documents to compare.")
        else:
            with st.spinner("Comparing research papers..."):
                try:
                    generate_comparison(uploaded_files)
                    st.success("Comparison report generated.")
                except Exception as e:
                    st.error(f"Failed to compare papers: {e}")

    if st.button("🔬 Detect Research Gaps", use_container_width=True):
        if not uploaded_files or len(uploaded_files) < 2:
            st.warning("Upload at least 2 research papers.")
        else:
            with st.spinner("Analyzing research papers..."):
                try:
                    generate_research_gaps(uploaded_files)
                    st.success("Research gap analysis generated.")
                except Exception as e:
                    st.error(f"Failed to detect research gaps: {e}")

    if st.button("🧪 Evaluate RAG", use_container_width=True):
        if st.session_state.vector_index is None or not st.session_state.chunks:
            st.warning("No vector database found. Upload/process documents first, or ensure a saved vector DB is loaded.")
        else:
            with st.spinner("Running RAG evaluation (this may take a moment)..."):
                try:
                    dataset_path = os.path.join("evaluation", "evaluation_dataset.json")
                    # Validate dataset exists for a clear error
                    load_evaluation_dataset(dataset_path)
                    llm = st.session_state.llm or initialize_llm()
                    st.session_state.llm = llm
                    report = evaluate_rag_system(
                        vector_index=st.session_state.vector_index,
                        chunks=st.session_state.chunks,
                        llm=llm,
                        dataset_path=dataset_path,
                    )
                    st.session_state.evaluation_report = report
                    st.success("RAG evaluation completed.")
                except FileNotFoundError as e:
                    st.error(f"Evaluation dataset missing: {e}")
                except Exception as e:
                    st.error(f"RAG evaluation failed: {e}")

    if process_clicked:
        if not uploaded_files:
            st.warning("Please upload at least one PDF.")
        else:
            with st.spinner("Processing documents..."):
                try:
                    process_documents(uploaded_files)
                    st.success(f"Processed {len(st.session_state.processed_files)} document(s).")
                except Exception as e:
                    st.error(f"Failed to process documents: {e}")

    if clear_clicked:
        st.session_state.messages = []
        st.session_state.followup_questions = []
        st.session_state.pending_question = None
        st.session_state.conversation_memory.clear_memory()
        st.rerun()

    st.divider()
    st.markdown("**Status**")
    if st.session_state.processed_files:
        st.success("Documents ready")
        for name in st.session_state.processed_files:
            st.caption(f"• {name}")
        st.caption(f"Chunks indexed: {len(st.session_state.chunks)}")
    else:
        st.info("No documents processed yet.")
    st.caption(f"Conversation memory: {st.session_state.conversation_memory.get_message_count()}/5 turns")

st.title("Research AI Assistant")
st.markdown(
    '<p class="small-muted">Ask questions about your uploaded research papers. Answers are generated using retrieved document context.</p>',
    unsafe_allow_html=True,
)

if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown(
            "Welcome! Upload one or more research PDFs in the sidebar, click **Process Documents**, then ask a question."
        )

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "sources" in msg:
            render_sources(msg["sources"])

typed_question = st.chat_input("Ask something about your research papers...")
question = typed_question if typed_question else st.session_state.pending_question

if question:
    st.session_state.pending_question = None
    st.session_state.followup_questions = []  # clear stale suggestions for new question

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    if st.session_state.vector_index is None or st.session_state.llm is None:
        answer = "Please upload and process documents first."
        sources = []
        with st.chat_message("assistant"):
            st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
    else:
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Get previous conversation history
                    chat_history = (
                        st.session_state.conversation_memory
                        .get_formatted_history()
                    )
                    # Generate RAG response
                    result = get_rag_response(
                        question,
                        st.session_state.vector_index,
                        st.session_state.chunks,
                        st.session_state.llm,
                        k=3,
                        chat_history=chat_history,
                    )
                    answer = result["answer"]
                    sources = result["sources"]
                except Exception as e:
                    answer = f"Error: {e}"
                    sources = []
            st.markdown(answer)
            render_sources(sources)

            # Save successful conversation to memory
            if (
                not answer.lower().startswith("error:")
                and st.session_state.vector_index is not None
                and "upload and process documents first" not in answer.lower()
            ):
                st.session_state.conversation_memory.add_message(
                    question,
                    answer,
                )

            # Generate follow-up questions
            if sources and not answer.lower().startswith("error:"):
                with st.spinner("Generating follow-up questions..."):
                    try:
                        followups = generate_followup_questions(
                            question,
                            answer,
                            sources,
                            count=4,
                        )
                    except Exception:
                        followups = []
                st.session_state.followup_questions = followups if followups else []

        st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})

if st.session_state.followup_questions:
    st.divider()
    st.markdown("### 💡 Suggested Follow-up Questions")
    for i, followup in enumerate(st.session_state.followup_questions):
        if st.button(
            followup,
            key=f"followup_{i}",
            use_container_width=True,
        ):
            st.session_state.pending_question = followup
            st.session_state.followup_questions = []
            st.rerun()

if st.session_state.document_summaries:
    st.divider()
    st.header("📚 AI Research Paper Summaries")
    for document_name, summary in st.session_state.document_summaries.items():
        with st.expander(f"📄 {document_name}"):
            st.markdown(summary)

if st.session_state.comparison_report:
    st.divider()
    st.header("📊 Multi-PDF Research Paper Comparison")
    st.markdown(st.session_state.comparison_report)

if st.session_state.research_gap_result:
    st.divider()
    st.header("Research Gap Analysis")
    st.markdown(st.session_state.research_gap_result)

if st.session_state.evaluation_report:
    st.divider()
    st.header("🧪 RAG Evaluation Dashboard")
    report = st.session_state.evaluation_report
    summary = report.get("summary", {}) or {}
    results = report.get("results", []) or []
    notes = report.get("notes", []) or []

    def _fmt_score(v):
        return "N/A" if v is None else f"{v}/100"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Questions", summary.get("total_questions", 0))
    c2.metric("Avg Answer Relevance", _fmt_score(summary.get("avg_answer_relevance")))
    c3.metric("Avg Faithfulness", _fmt_score(summary.get("avg_faithfulness")))
    c4.metric("Avg Context Relevance", _fmt_score(summary.get("avg_context_relevance")))

    c5, c6, c7 = st.columns(3)
    c5.metric("Avg Answer Correctness", _fmt_score(summary.get("avg_answer_correctness")))
    shr = summary.get("source_hit_rate_percent")
    c6.metric("Source Hit Rate", "N/A" if shr is None else f"{shr}%")
    art = summary.get("avg_response_time_seconds")
    c7.metric("Avg Response Time", "N/A" if art is None else f"{art} s")

    st.markdown("#### Per-question Results")
    for i, item in enumerate(results, start=1):
        q = item.get("question", "")
        scores = item.get("scores", {}) or {}
        with st.expander(f"Q{i}: {q}", expanded=False):
            st.markdown("**Question**")
            st.write(q)
            st.markdown("**Generated Answer**")
            st.write(item.get("generated_answer", ""))
            st.markdown("**Expected Answer**")
            st.write(item.get("expected_answer", ""))

            st.markdown("**Evaluation Scores (automated LLM evaluation, 0-100)**")
            for name, key in [
                ("Answer Relevance", "answer_relevance"),
                ("Faithfulness", "faithfulness"),
                ("Context Relevance", "context_relevance"),
                ("Answer Correctness", "answer_correctness"),
            ]:
                s = scores.get(key, {}) or {}
                st.write(f"- **{name}:** {s.get('score', 'N/A')}/100 - {s.get('reason', '')}")

            st.markdown("**Source Hit / Timing**")
            st.write(f"- Expected source: `{item.get('expected_source', '')}`")
            st.write(f"- Source found in retrieved chunks: `{item.get('source_found')}`")
            st.write(f"- Response time: `{item.get('response_time_seconds')} s`")
            st.write(f"- Contextualized question: {item.get('contextual_question', '')}")

            st.markdown("**Retrieved Sources**")
            srcs = item.get("sources", []) or []
            if not srcs:
                st.caption("No sources retrieved.")
            else:
                for s in srcs:
                    st.caption(f"- {s.get('document_name')} (p.{s.get('page_number')})")
                    with st.expander(f"Source text: {s.get('document_name')} p.{s.get('page_number')}", expanded=False):
                        st.code(s.get("content", ""))

            if item.get("error"):
                st.error(f"Item error: {item['error']}")

    if notes:
        st.markdown("#### Evaluation Notes")
        for note in notes:
            st.caption(f"- {note}")
