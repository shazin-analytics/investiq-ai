
from pathlib import Path

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings


def create_vector_store(
    persist_directory: str = "data/chroma_db",
    collection_name: str = "investor_documents"
):
    """
    Initialize a local ChromaDB vector store
    using Ollama embeddings.
    """

    # Initialize free local embedding model
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    # Create local database directory
    Path(persist_directory).mkdir(
        parents=True,
        exist_ok=True
    )

    # Initialize ChromaDB
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_directory
    )

    print("ChromaDB initialized successfully!")
    print(f"Database location: {persist_directory}")
    print(f"Collection: {collection_name}")

    return vector_store


if __name__ == "__main__":
    create_vector_store()
