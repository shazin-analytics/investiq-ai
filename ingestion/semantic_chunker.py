
from pathlib import Path

from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
from langchain_ollama import OllamaEmbeddings


class BatchedEmbeddings:
    """Send embedding requests to Ollama in smaller batches."""

    def __init__(self, embeddings, batch_size=25):
        self.embeddings = embeddings
        self.batch_size = batch_size

    def embed_documents(self, texts):
        all_embeddings = []

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]

            print(
                f"Embedding sentences "
                f"{start + 1} to {start + len(batch)} "
                f"of {len(texts)}"
            )

            batch_embeddings = self.embeddings.embed_documents(batch)
            all_embeddings.extend(batch_embeddings)

        return all_embeddings

    def embed_query(self, text):
        return self.embeddings.embed_query(text)


def read_markdown(markdown_file: str) -> str:
    return Path(markdown_file).read_text(encoding="utf-8")


def chunk_markdown(markdown_file: str, embeddings) -> list[Document]:
    markdown_content = read_markdown(markdown_file)

    batched_embeddings = BatchedEmbeddings(
        embeddings=embeddings,
        batch_size=25
    )

    splitter = SemanticChunker(
        embeddings=batched_embeddings,
        breakpoint_threshold_type="percentile"
    )

    return splitter.create_documents([markdown_content])


if __name__ == "__main__":
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    repo_root = Path(__file__).resolve().parents[1]
    markdown_file = repo_root / "data" / "markdown" / "2024_Microsoft.md"

    chunks = chunk_markdown(str(markdown_file), embeddings)

    print(f"\nSuccessfully generated {len(chunks)} chunks.")
