from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
import hashlib

embeddings = OllamaEmbeddings(model="nomic-embed-text")

vector_store = Chroma(
    collection_name="investor_documents",
    embedding_function=embeddings,
    persist_directory="data/chroma_db"
)

collection = vector_store._collection

results = collection.get(
    include=["documents", "metadatas"]
)

seen = set()
duplicate_ids = []

for record_id, document, metadata in zip(
    results["ids"],
    results["documents"],
    results["metadatas"]
):
    if metadata.get("company") == "Tesla":
        content_hash = hashlib.sha256(
            document.encode("utf-8")
        ).hexdigest()

        if content_hash in seen:
            duplicate_ids.append(record_id)
        else:
            seen.add(content_hash)

print("Duplicate records found:", len(duplicate_ids))

if duplicate_ids:
    collection.delete(ids=duplicate_ids)
    print("Duplicate Tesla records deleted successfully.")

print("Remaining ChromaDB records:", collection.count())