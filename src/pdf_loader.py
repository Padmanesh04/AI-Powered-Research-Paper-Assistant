import os

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from pypdf import PdfReader


def extract_text_from_pdf(file_path: str, document_name=None):
    reader = PdfReader(file_path)
    extracted_pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text and text.strip():
            extracted_pages.append(
                {
                    "document_name": document_name or os.path.basename(file_path),
                    "page_number": page_number,
                    "text": text,
                }
            )
    return extracted_pages


def load_pdf(file_path: str):
    loader = PyPDFLoader(file_path)
    return loader.load()


def load_documents(directory: str = "documents"):
    if not os.path.isdir(directory):
        return []
    loader = DirectoryLoader(
        directory,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=False,
        silent_errors=True,
    )
    return loader.load()
