
from pathlib import Path

from langchain_ollama import OllamaEmbeddings

from ingestion.pdf_to_markdown import PDFToMarkdownConverter
from ingestion.semantic_chunker import chunk_markdown

from vectorstore.chroma_store import (
    ChromaVectorStore,
    Retriever
)

from rag.kpi_extractor_rag import (
    extract_financial_metrics,
    load_markdown_report,
    extract_qualitative_insights
)

from database.save_metrics import save_metrics


def parse_company_year(pdf_file: Path) -> tuple[str, int]:
    """Extract company name and financial year from PDF filename."""

    parts = pdf_file.stem.split("_")

    if len(parts) < 2:
        raise ValueError(
            f"Invalid PDF filename format: {pdf_file.name}"
        )

    if parts[0].isdigit():
        year = int(parts[0])
        company = "_".join(parts[1:])
    else:
        company = parts[0]
        if not parts[1].isdigit():
            raise ValueError(
                f"Invalid PDF filename format: {pdf_file.name}"
            )
        year = int(parts[1])

    if not company:
        raise ValueError(
            f"Company name missing in filename: {pdf_file.name}"
        )

    return company, year


def ingest_document(
    pdf_path: str,
    embeddings,
    vector_store
) -> None:
    """Ingest one annual report and save financial and qualitative metrics."""

    pdf_file = Path(pdf_path)
    company, year = parse_company_year(pdf_file)

    print(f"\n{'=' * 55}")
    print(f"Processing {company} ({year})")
    print(f"{'=' * 55}")

    # Step 1: Convert PDF to Markdown if needed.
    markdown_file = Path("data/markdown") / f"{pdf_file.stem}.md"

    if not markdown_file.exists():
        print("Converting PDF to Markdown...")

        converter = PDFToMarkdownConverter()

        markdown_file = Path(
            converter.convert_pdf(
                pdf_path=str(pdf_file),
                output_dir="data/markdown"
            )
        )
    else:
        print("Markdown file already exists.")

    # Step 2: Store document chunks in ChromaDB if needed.
    if vector_store.has_document(pdf_file.name):
        print("Document already exists in ChromaDB. Reusing existing chunks.")
    else:
        print("Creating semantic chunks...")

        chunks = chunk_markdown(
            markdown_file=str(markdown_file),
            embeddings=embeddings
        )

        print(f"Generated {len(chunks)} chunks.")

        vector_store.upload_chunks(
            chunks=chunks,
            embeddings=embeddings,
            company=company,
            year=str(year),
            source_file=pdf_file.name
        )

        print(f"Stored {company} chunks in ChromaDB.")

    # Step 3: Extract financial KPIs.
    print("\nExtracting financial KPIs...")

    retriever = Retriever(vector_store.client)

    metrics = extract_financial_metrics(
        retriever=retriever,
        company=company,
        year=year
    )

    if metrics is None:
        metrics = {}

    # Step 4: Extract qualitative findings from the existing Markdown.
    print("\nExtracting risk factors and growth drivers...")

    report = load_markdown_report(company, year)

    if not report:
        raise ValueError(
            f"Markdown report is empty or unavailable for {company} {year}."
        )

    risks, growth = extract_qualitative_insights(
        report,
        company,
        year
    )

    metrics["Top Risk Factors"] = risks
    metrics["Top Growth Drivers"] = growth

    # Step 5: Display extracted findings.
    print("\n" + "=" * 55)
    print(f"EXTRACTED METRICS: {company} ({year})")
    print("=" * 55)

    for key, value in metrics.items():
        print(f"\n{key}:")
        print(value)

    print("=" * 55)

    # Step 6: Save everything to PostgreSQL.
    save_metrics(
        company=company,
        year=year,
        metrics=metrics
    )

    print(
        f"\nSuccessfully saved financial and qualitative metrics "
        f"for {company} ({year})."
    )


def ingest_directory(input_dir: str) -> None:
    """Process all annual report PDFs in a directory."""

    input_path = Path(input_dir)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input directory not found: {input_path}"
        )

    pdf_files = sorted(input_path.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in {input_path}.")
        return

    print(f"\nFound {len(pdf_files)} PDF(s).")

    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    vector_store = ChromaVectorStore(
        embeddings=embeddings,
        persist_directory="data/chroma_db",
        collection_name="investor_documents"
    )

    successful = 0
    failed = 0

    for pdf_file in pdf_files:
        try:
            ingest_document(
                pdf_path=str(pdf_file),
                embeddings=embeddings,
                vector_store=vector_store
            )
            successful += 1

        except Exception as error:
            failed += 1
            print(
                f"\nError processing {pdf_file.name}: {error}"
            )

    print(f"\n{'=' * 55}")
    print("INGESTION SUMMARY")
    print(f"{'=' * 55}")
    print(f"Total PDFs: {len(pdf_files)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"{'=' * 55}")


if __name__ == "__main__":
    ingest_directory("data/raw_pdfs")
