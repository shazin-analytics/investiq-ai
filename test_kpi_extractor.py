from langchain_ollama import OllamaEmbeddings

from vectorstore.chroma_store import (
    ChromaVectorStore,
    Retriever
)

from rag.kpi_extractor_rag import extract_financial_metrics


embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

vector_store = ChromaVectorStore(
    embeddings=embeddings,
    persist_directory="data/chroma_db",
    collection_name="investor_documents"
)

retriever = Retriever(vector_store.client)

metrics = extract_financial_metrics(
    retriever=retriever,
    company="Microsoft",
    year=2024
)

print("\nFINAL EXTRACTED METRICS:")
print(metrics)