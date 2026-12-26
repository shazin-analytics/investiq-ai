
import re
from pathlib import Path
from langchain_ollama import OllamaEmbeddings

text = Path("data/markdown/2024_Microsoft.md").read_text(
    encoding="utf-8"
)

sentences = [
    sentence.strip()
    for sentence in re.split(r"(?<=[.!?])\s+", text)
    if sentence.strip()
]

print("Total sentences:", len(sentences))

embeddings = OllamaEmbeddings(model="nomic-embed-text")

for batch_size in [10, 25, 50]:
    print(f"\nTesting batch size: {batch_size}")

    try:
        batch = sentences[:batch_size]
        result = embeddings.embed_documents(batch)

        print("SUCCESS:", len(result), "embeddings generated")

    except Exception as error:
        print("FAILED:", str(error))
        break
