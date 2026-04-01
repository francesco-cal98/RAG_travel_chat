"""
rag_chain.py — Build a RAG chain: retrieve relevant chunks from ChromaDB,
then pass them as context to Groq/Llama to generate a grounded answer.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

# ── Paths & config ─────────────────────────────────────────────────────────────
CHROMA_DIR     = Path(__file__).parent.parent / "data" / "chroma_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL       = "llama-3.3-70b-versatile"

# ── Prompt ─────────────────────────────────────────────────────────────────────
# {context} = retrieved chunks | {question} = user query
PROMPT_TEMPLATE = """You are a knowledgeable travel assistant.
Use ONLY the context below to answer the question.
If the answer is not in the context, say "I don't have that information in my travel guides."

Context:
{context}

Question: {question}

Answer:"""


def format_docs(docs: list) -> str:
    """Concatenate retrieved chunks into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain():
    """
    Assemble the RAG chain as a LangChain LCEL pipeline:
      question → retriever → prompt → LLM → string output
    """
    # 1. Vectorstore retriever — fetches top-3 most relevant chunks
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 2. Prompt template
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    # 3. Groq LLM
    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=0.2,          # low = more factual, less creative
        api_key=os.getenv("GROQ_API_KEY"),
    )

    # 4. LCEL chain — | is the pipe operator, chains steps left to right
    chain = (
        {
            "context": retriever | format_docs,   # retrieve → format
            "question": RunnablePassthrough(),     # pass question through unchanged
        }
        | prompt
        | llm
        | StrOutputParser()                        # extract plain string from LLM response
    )

    return chain


if __name__ == "__main__":
    chain = build_rag_chain()
    question = "What are the top attractions to visit?"
    print(f"Question: {question}\n")
    answer = chain.invoke(question)
    print(f"Answer:\n{answer}")
