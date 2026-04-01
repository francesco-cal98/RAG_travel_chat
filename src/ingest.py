"""
ingest.py — Load travel guide PDFs, split into chunks, embed and store in ChromaDB.
Run this once (or whenever you add new PDFs) to build the knowledge base.
"""

import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# ── Paths ──────────────────────────────────────────────────────────────────────
PDF_DIR    = Path(__file__).parent.parent / "data" / "pdfs"
CHROMA_DIR = Path(__file__).parent.parent / "data" / "chroma_db"

# ── Embedding model (runs locally, no API key needed) ─────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def load_pdfs(pdf_dir: Path) -> list:
    """Load all PDFs from a directory. Returns a list of Document objects."""
    loader = PyPDFDirectoryLoader(str(pdf_dir))
    documents = loader.load()
    print(f"Loaded {len(documents)} pages from {pdf_dir}")
    return documents


def split_documents(documents: list) -> list:
    """
    Split documents into overlapping chunks.
    - chunk_size: max characters per chunk
    - chunk_overlap: characters shared between consecutive chunks
      (helps avoid losing context at boundaries)
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=150,
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")
    return chunks


def build_vectorstore(chunks: list, persist_dir: Path) -> Chroma:
    """
    Embed each chunk with a local HuggingFace model and store in ChromaDB.
    The store is persisted to disk so we don't re-embed on every run.
    """
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(persist_dir),
    )
    print(f"Vectorstore saved to {persist_dir}")
    return vectorstore


def ingest():
    """Full pipeline: load → split → embed → store."""
    documents = load_pdfs(PDF_DIR)

    if not documents:
        print("No PDFs found. Add PDFs to data/pdfs/ and re-run.")
        return

    chunks = split_documents(documents)
    build_vectorstore(chunks, CHROMA_DIR)
    print("Ingestion complete.")


if __name__ == "__main__":
    ingest()
