# INVESTIQ - AI-Powered Investor Intelligence Platform

An AI-powered financial research platform that combines Retrieval-Augmented Generation (RAG), Large Language Models (LLMs), and financial data analytics to help users explore company performance and generate financial insights.

## Overview

INVESTIQ transforms company financial reports into an interactive financial intelligence experience.

The platform currently supports financial research and comparison using FY2024 reports from:

- Apple
- Microsoft
- Tesla

It combines structured financial metrics, document retrieval, and locally hosted AI models to provide an integrated research experience.

## Key Features

- **AI Research Assistant:** Ask questions about company financial performance and business information.
- **Retrieval-Augmented Generation:** Retrieve relevant information from financial documents.
- **Financial Analytics:** Explore revenue, net income, operating income, cash flow, assets, and liabilities.
- **Company Comparison:** Compare financial performance across multiple companies.
- **Interactive Dashboard:** Visualize financial metrics and company performance.
- **Financial Reports:** Generate downloadable PDF reports.
- **Local LLM Integration:** Run AI models locally using Ollama.
- **Conversation Context:** Support contextual follow-up questions in AI research.

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python 3.12 |
| Backend | FastAPI |
| AI Architecture | RAG |
| LLM | Llama 3.2 |
| LLM Runtime | Ollama |
| Embeddings | Nomic Embed Text |
| Vector Database | ChromaDB |
| Relational Database | PostgreSQL |
| Frontend | HTML, CSS, JavaScript |
| Environment Management | uv |
| PDF Generation | ReportLab |

## System Architecture

```mermaid
flowchart TD
    A[User] --> B[Web Interface]
    B --> C[FastAPI Backend]

    C --> D[Dashboard]
    C --> E[Company Comparison]
    C --> F[AI Research Assistant]
    C --> G[PDF Reports]

    D --> H[(PostgreSQL)]
    E --> H
    F --> H

    F --> I[RAG Pipeline]
    I --> J[ChromaDB]
    I --> K[Ollama - Llama 3.2]

    L[Financial Reports] --> M[Document Ingestion]
    M --> N[Text Extraction and Chunking]
    N --> O[Embeddings]
    O --> J
```

## Project Structure

```text
investiq-ai/
|
|-- api/
|-- config/
|-- data/
|-- database/
|-- extraction/
|-- ingestion/
|-- llm/
|-- rag/
|-- routes/
|-- screenshots/
|-- static/
|-- templates/
|-- vectorstore/
|
|-- .env.example
|-- .gitignore
|-- main_app.py
|-- pyproject.toml
|-- requirements.txt
|-- uv.lock
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/shazin-analytics/investiq-ai.git
cd investiq-ai
```

### 2. Install Requirements

Install Python 3.12 and uv.

```bash
uv sync
uv pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create your local environment file:

```bash
copy .env.example .env
```

Update the PostgreSQL credentials in `.env`:

```env
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DATABASE=investor_intelligence
POSTGRES_USER=your_postgres_username
POSTGRES_PASSWORD=your_postgres_password
POSTGRES_SSLMODE=prefer
```

Ensure PostgreSQL is running and the configured database exists.

### 4. Configure Ollama

Install Ollama and download the required models:

```bash
ollama pull llama3.2:1b
ollama pull nomic-embed-text
```

Ensure the Ollama service is running.

### 5. Run the Application

Start the FastAPI application:

```bash
uv run uvicorn main_app:app --reload
```

Open the application:

http://127.0.0.1:8000

## Application Modules

| Module | Description |
|---|---|
| Dashboard | Financial overview and analytics |
| Company Comparison | Comparative financial analysis |
| AI Research | AI-powered financial question answering |
| Reports | Financial report generation |

## Current Dataset

The current research dataset includes FY2024 financial information for Apple, Microsoft, and Tesla.

The platform is designed to demonstrate how document intelligence, structured financial data, and locally hosted LLMs can work together in a financial research application.

## Future Improvements

- Expand company coverage.
- Improve RAG evaluation and retrieval accuracy.
- Add additional financial ratios and analytical insights.
- Implement production deployment.
- Enhance AI response evaluation and reliability.

## Author

**Shazin**

AI Engineering | Generative AI | RAG | LLM Applications

---

Built as an AI engineering portfolio project.
