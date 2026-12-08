# 📚 AI-Powered Research Paper Assistant

An intelligent research assistant powered by Large Language Models (LLMs) and Retrieval-Augmented Generation (RAG) that helps users analyze, understand, compare, and extract insights from multiple academic research papers.

## 🚀 Project Overview

The AI-Powered Research Paper Assistant allows users to upload academic PDF documents and interact with them through a conversational AI interface.

It uses semantic search, FAISS vector storage, and Google's Gemini LLM to generate context-grounded answers with document and page-level references.

## ✨ Key Features

- **Multi-PDF Upload:** Upload and process multiple academic research papers.
- **Semantic Search:** Retrieve relevant document chunks using Sentence Transformers and FAISS.
- **AI Question Answering:** Generate context-grounded answers using Gemini and RAG.
- **Document Summarization:** Generate structured research paper summaries.
- **Research Paper Comparison:** Compare multiple papers and identify similarities and differences.
- **Research Gap Detection:** Identify potential research gaps and future research opportunities.
- **Follow-up Questions:** Generate contextual questions automatically.
- **Conversation Memory:** Maintain context across multiple interactions.
- **Persistent Vector Storage:** Save and restore processed document embeddings and metadata.
- **RAG Evaluation:** Evaluate answer relevance, faithfulness, context relevance, correctness, source retrieval, and response time.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| LLM | Google Gemini |
| Embeddings | Sentence Transformers |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| PDF Processing | pypdf |
| NLP / Generative AI | LLM, RAG |
| Evaluation | Gemini-based evaluation |

## 🏗️ Architecture

The application follows a Retrieval-Augmented Generation architecture.

PDF Documents → Text Extraction → Text Chunking → Embeddings → FAISS Vector Database → Semantic Retrieval → Gemini LLM → Context-Grounded Answer.

## 📂 Project Structure

```text
Research-Paper-Assistant/
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
│
├── src/
│   ├── pdf_loader.py
│   ├── text_splitter.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── rag_pipeline.py
│   ├── document_summarizer.py
│   ├── paper_comparator.py
│   ├── research_gap_analyzer.py
│   ├── question_generator.py
│   ├── conversation_memory.py
│   └── rag_evaluator.py
│
├── documents/
│
├── evaluation/
│   └── evaluation_dataset.json
│
└── vector_db/
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Research-Paper-Assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure API Key

Create a `.env` file in the project root.

```env
GOOGLE_API_KEY=your_google_gemini_api_key
```

Never upload your actual API key to GitHub.

### 6. Run the application

```bash
streamlit run app.py
```

Open the local Streamlit URL displayed in your terminal.

## 📊 RAG Evaluation

The application includes an evaluation module that measures:

- Answer Relevance
- Faithfulness
- Context Relevance
- Answer Correctness
- Source Hit Rate
- Average Response Time

Evaluation results are displayed through an interactive Streamlit dashboard.

## 🔮 Future Enhancements

- Advanced hybrid search.
- Improved retrieval accuracy.
- Research report export.
- User authentication.
- Multiple knowledge-base management.
- Cloud deployment.

## 👨‍💻 Author

Padmanesh

AI & Machine Learning Engineering Student
