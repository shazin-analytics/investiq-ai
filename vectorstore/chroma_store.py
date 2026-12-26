
import hashlib
import re
from pathlib import Path

from langchain_chroma import Chroma


class ChromaVectorStore:
    """Local ChromaDB vector store."""

    def __init__(
        self,
        embeddings,
        persist_directory: str = "data/chroma_db",
        collection_name: str = "investor_documents",
    ) -> None:

        self.embeddings = embeddings

        Path(persist_directory).mkdir(
            parents=True,
            exist_ok=True,
        )

        self.vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=persist_directory,
        )

        self.client = self.vector_store

    def has_document(self, source_file: str) -> bool:
        """Check whether a PDF has already been stored."""

        results = self.vector_store._collection.get(
            where={"source_file": source_file},
            limit=1,
        )

        return len(results["ids"]) > 0

    def upload_chunks(
        self,
        chunks,
        embeddings,
        company: str,
        year: str,
        source_file: str,
    ) -> None:
        """Store document chunks using stable IDs."""

        documents = []
        ids = []

        for chunk in chunks:

            chunk.metadata.update({
                "company": company,
                "year": str(year),
                "source_file": source_file,
            })

            unique_text = (
                f"{company}|{year}|{source_file}|"
                f"{chunk.page_content}"
            )

            chunk_id = hashlib.sha256(
                unique_text.encode("utf-8")
            ).hexdigest()

            documents.append(chunk)
            ids.append(chunk_id)

        if documents:

            self.vector_store.add_documents(
                documents=documents,
                ids=ids,
            )

        print(
            f"Uploaded {len(documents)} chunks "
            "to ChromaDB."
        )


class Retriever:
    """Retrieve unique documents with Chroma distance scores."""

    def __init__(self, client):
        self.client = client

    def invoke(
        self,
        query: str,
        company: str | None = None,
        year: int | None = None,
        top_k: int = 20,
    ) -> list:

        filters = []

        if company:
            filters.append({"company": company})

        if year is not None:
            filters.append({"year": str(year)})

        where = None

        if len(filters) == 1:
            where = filters[0]

        elif len(filters) > 1:
            where = {"$and": filters}

        # Retrieve extra candidates before deduplication.
        candidate_k = max(top_k * 4, 20)

        results = self.client.similarity_search_with_score(
            query=query,
            k=candidate_k,
            filter=where,
        )

        unique_documents = []
        seen_content = set()

        for document, distance in results:

            normalized_content = re.sub(
                r"\s+",
                " ",
                document.page_content,
            ).strip()

            content_hash = hashlib.sha256(
                normalized_content.encode("utf-8")
            ).hexdigest()

            if content_hash in seen_content:
                continue

            seen_content.add(content_hash)

            # Keep the distance available for inspection.
            document.metadata["_retrieval_distance"] = float(distance)

            unique_documents.append(document)

            if len(unique_documents) >= top_k:
                break

        print(
            f"Retrieved {len(results)} candidate chunks. "
            f"Returning {len(unique_documents)} unique chunks."
        )

        for index, document in enumerate(unique_documents, start=1):
            print(
                f"Result {index}: "
                f"distance={document.metadata['_retrieval_distance']:.4f}, "
                f"file={document.metadata.get('source_file', 'Unknown')}"
            )

        return unique_documents
