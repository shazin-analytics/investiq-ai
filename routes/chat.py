import hashlib
import re
from pathlib import Path
from threading import Lock

from fastapi import APIRouter, HTTPException
from langchain_ollama import ChatOllama, OllamaEmbeddings
from pydantic import BaseModel, Field
from sqlalchemy import text

from database.postgres_sql import get_engine
from vectorstore.chroma_store import ChromaVectorStore, Retriever


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]
CHROMA_DIRECTORY = BASE_DIR / "data" / "chroma_db"

EMBEDDING_MODEL = "nomic-embed-text:latest"
LLM_MODEL = "llama3.2:1b"

TOP_K = 6
CANDIDATE_K = 20
RRF_K = 60

SUPPORTED_COMPANIES = ("Apple", "Microsoft", "Tesla")


# ==========================================
# 2. INITIALIZE LLM
# ==========================================

llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0,
    num_ctx=2048,
    num_predict=512,
    num_gpu=0,
)


# ==========================================
# 3. INITIALIZE CHROMADB
# ==========================================

embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

vector_store = ChromaVectorStore(
    embeddings=embeddings,
    persist_directory=str(CHROMA_DIRECTORY),
    collection_name="investor_documents",
)

retriever = Retriever(vector_store.vector_store)


# ==========================================
# 4. API AND REQUEST MODELS
# ==========================================

router = APIRouter(
    prefix="/api",
    tags=["AI Research"],
)


class ChatRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    company: str | None = None
    year: int | None = None
    conversation_id: str = Field(min_length=1, max_length=100)


class ClearChatRequest(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=100)


# ==========================================
# 5. CONVERSATION MEMORY
# ==========================================

CONVERSATION_HISTORY: dict[str, list[dict]] = {}
CONVERSATION_LOCK = Lock()

MAX_HISTORY_TURNS = 8
MAX_HISTORY_ANSWER_CHARS = 1200


def get_conversation_history(
    conversation_id: str,
) -> list[dict]:
    with CONVERSATION_LOCK:
        return list(
            CONVERSATION_HISTORY.get(conversation_id, [])
        )


def save_conversation_turn(
    conversation_id: str,
    question: str,
    answer: str,
    company: str | None,
    year: int | None,
) -> None:
    turn = {
        "question": question[:2000],
        "answer": answer[:MAX_HISTORY_ANSWER_CHARS],
        "company": company,
        "year": year,
    }

    with CONVERSATION_LOCK:
        history = CONVERSATION_HISTORY.setdefault(
            conversation_id, []
        )
        history.append(turn)
        CONVERSATION_HISTORY[conversation_id] = (
            history[-MAX_HISTORY_TURNS:]
        )


def build_contextual_question(
    question: str,
    history: list[dict],
) -> str:
    if not history:
        return question

    normalized = question.lower().strip().rstrip("?.! ")

    explicit_topics = (
        "revenue", "sales", "net income", "net profit",
        "operating income", "operating profit", "cash flow",
        "assets", "liabilities", "risk", "risks",
        "growth driver", "growth drivers", "profitability",
        "competition", "business model",
    )

    if any(term in normalized for term in explicit_topics):
        return question

    follow_up_patterns = (
        r"^(why|how|what about that|what about it|what does that mean)",
        r"^(explain|elaborate|expand|tell me more|give me more|more details)",
        r"^(can you explain|could you explain|and why|how so|what else)",
        r"^(is that|was that|does it|did it|can it|could it)\b",
        r"^(it|its|they|their|this|that|those)\b",
    )

    if not any(
        re.search(pattern, normalized)
        for pattern in follow_up_patterns
    ):
        return question

    previous = history[-1]

    return (
        "Conversation context for interpreting the current follow-up:\n"
        f"Previous question: {previous['question']}\n"
        f"Previous answer: {previous['answer']}\n"
        f"Current question: {question}"
    )


# ==========================================
# 6. FINANCIAL NUMBER PARSING
# ==========================================

def parse_financial_number(value) -> float | None:
    """
    Extract the numeric amount from stored financial values.

    Supports values such as:
        391035                    -> 391035.0
        "$391,035"                -> 391035.0
        "$391,035 million (USD)"  -> 391035.0
        "(1,250) million (USD)"   -> -1250.0
        None                      -> None

    The stored unit is preserved; this function does not convert
    between thousands, millions or billions.
    """

    if value is None:
        return None

    if isinstance(value, (int, float)):
        return float(value)

    cleaned = str(value).strip()
    if not cleaned:
        return None

    # Parentheses around the amount indicate a negative value.
    negative = bool(re.search(r"\(\s*[-+]?\s*\$?\s*\d", cleaned))

    # Extract the numeric amount and ignore trailing unit/currency labels.
    match = re.search(r"[-+]?\s*\$?\s*\d[\d,]*(?:\.\d+)?", cleaned)
    if not match:
        return None

    numeric_text = re.sub(r"[$,\s]", "", match.group(0))

    try:
        number = float(numeric_text)
        return -abs(number) if negative else number
    except (ValueError, TypeError):
        return None


# ==========================================
# 7. FINANCIAL KPI DEFINITIONS
# ==========================================

# SQL column names come only from this fixed whitelist.

FINANCIAL_METRICS = {
    "revenue": {
        "column": "revenue",
        "label": "Revenue",
        "keywords": ("revenue", "revenues", "sales"),
    },
    "net_income": {
        "column": "net_income",
        "label": "Net Income",
        "keywords": ("net income", "net profit"),
    },
    "operating_income": {
        "column": "operating_income",
        "label": "Operating Income",
        "keywords": ("operating income", "operating profit"),
    },
    "cash_flow": {
        "column": "cash_flow",
        "label": "Cash Flow from Operating Activities",
        "keywords": (
            "operating cash flow",
            "cash flow from operating activities",
            "cash generated by operating activities",
            "cash flow",
        ),
    },
    "total_assets": {
        "column": "total_assets",
        "label": "Total Assets",
        "keywords": ("total assets",),
    },
    "total_liabilities": {
        "column": "total_liabilities",
        "label": "Total Liabilities",
        "keywords": ("total liabilities",),
    },
}


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def detect_companies(question: str) -> list[str]:
    """Find supported companies in the order mentioned."""

    matches = []

    for company in SUPPORTED_COMPANIES:
        match = re.search(
            rf"\b{re.escape(company)}\b",
            question,
            re.IGNORECASE,
        )

        if match:
            matches.append((match.start(), company))

    return [company for _, company in sorted(matches)]


def detect_comparison_metrics(question: str) -> list[dict]:
    """Find all financial metrics mentioned in a question."""

    normalized = re.sub(
        r"\s+", " ", question.lower()
    ).strip()

    return [
        metric
        for metric in FINANCIAL_METRICS.values()
        if any(
            re.search(
                rf"\b{re.escape(keyword)}\b",
                normalized,
            )
            for keyword in metric["keywords"]
        )
    ]


def detect_financial_metric(
    question: str,
) -> dict | None:
    """Detect a single financial KPI."""

    explanatory_terms = {
        "why", "explain", "reason", "reasons",
        "driver", "drivers", "growth", "decline",
        "declined", "increase", "increased",
        "decrease", "decreased", "trend", "trends",
        "strategy", "strategies", "factors",
        "impact", "impacts",
    }

    if tokenize(question) & explanatory_terms:
        return None

    metrics = detect_comparison_metrics(question)

    return metrics[0] if metrics else None


def format_financial_value(value) -> str:
    """Format a stored value without changing its units."""

    number = parse_financial_number(value)

    if number is None:
        return str(value).strip()

    if number.is_integer():
        return f"{number:,.0f}"

    return f"{number:,.2f}"


# ==========================================
# 8. SINGLE-COMPANY FINANCIAL LOOKUP
# ==========================================


def get_financial_metric_answer(
    question: str,
    company: str | None,
    year: int | None,
) -> dict | None:
    """Retrieve one or more requested financial KPIs for one company."""

    metrics = detect_comparison_metrics(question)
    if not metrics:
        return None

    # Do not treat explanatory questions as direct database KPI lookups.
    explanatory_terms = {
        "why", "explain", "reason", "reasons", "driver", "drivers",
        "growth", "decline", "declined", "increase", "increased",
        "decrease", "decreased", "trend", "trends", "strategy",
        "strategies", "factors", "impact", "impacts",
    }
    if tokenize(question) & explanatory_terms:
        return None

    if not company or year is None:
        return {
            "answer": (
                "Please select a company and financial year "
                "before asking for financial metrics."
            ),
            "sources": [],
        }

    columns = ", ".join(metric["column"] for metric in metrics)
    query = text(f"""
        SELECT {columns}
        FROM financial_metrics
        WHERE LOWER(company) = LOWER(:company)
          AND year = :year
        ORDER BY created_at DESC, id DESC
        LIMIT 1
    """)

    with get_engine().connect() as connection:
        row = connection.execute(
            query, {"company": company, "year": year}
        ).fetchone()

    if row is None:
        return {
            "answer": f"No stored financial metrics were found for {company} ({year}).",
            "sources": [],
        }

    lines = [f"## Financial metrics — {company} ({year})", ""]
    excerpts = []
    for index, metric in enumerate(metrics):
        raw_value = row[index]
        if raw_value is None or not str(raw_value).strip():
            lines.append(f"- **{metric['label']}:** Not available")
            continue

        value = format_financial_value(raw_value)
        lines.append(f"- **{metric['label']}:** **{value}** [DB1]")
        excerpts.append(f"{metric['label']}: {value}")

    if not excerpts:
        return {
            "answer": f"No requested KPI values were available for {company} ({year}).",
            "sources": [],
        }

    lines.extend([
        "",
        "*Source: PostgreSQL financial_metrics table. Values retain their stored units.*",
    ])
    return {
        "answer": "\n".join(lines),
        "sources": [{
            "source_id": "DB1",
            "company": company,
            "year": year,
            "source_file": "PostgreSQL financial_metrics",
            "excerpt": "; ".join(excerpts),
            "distance": None,
        }],
    }



def is_net_income_margin_question(question: str) -> bool:
    normalized = re.sub(r"\s+", " ", question.lower()).strip()
    return bool(re.search(
        r"\b(net income margin|net profit margin|profit margin|"
        r"highest margin|best margin|most profitable by margin)\b",
        normalized,
    ))


def get_net_income_margin_comparison(
    question: str,
    year: int | None,
) -> dict | None:
    """Calculate net income margins from stored revenue and net income."""

    if not is_net_income_margin_question(question):
        return None

    companies = detect_companies(question)
    if not companies:
        companies = list(SUPPORTED_COMPANIES)

    years = set(re.findall(r"\b(?:19|20)\d{2}\b", question))
    if len(years) > 1:
        return {"answer": "Please compare companies for one financial year at a time.", "sources": []}
    if years:
        year = int(next(iter(years)))
    if year is None:
        return {"answer": "Please select a financial year.", "sources": []}

    query = text("""
        SELECT revenue, net_income
        FROM financial_metrics
        WHERE LOWER(company) = LOWER(:company)
          AND year = :year
        ORDER BY created_at DESC, id DESC
        LIMIT 1
    """)

    results = []
    sources = []
    with get_engine().connect() as connection:
        for company in companies:
            row = connection.execute(
                query, {"company": company, "year": year}
            ).fetchone()
            if row is None:
                results.append({
                    "company": company, "revenue": None,
                    "net_income": None, "margin": None,
                })
                continue

            revenue = parse_financial_number(row[0])
            net_income = parse_financial_number(row[1])
            margin = (
                (net_income / revenue) * 100
                if revenue is not None and revenue != 0 and net_income is not None
                else None
            )
            results.append({
                "company": company, "revenue": row[0],
                "net_income": row[1], "margin": margin,
            })
            if revenue is not None and net_income is not None:
                sources.append({
                    "source_id": f"DB{len(sources) + 1}",
                    "company": company,
                    "year": year,
                    "source_file": "PostgreSQL financial_metrics",
                    "excerpt": (
                        f"Revenue: {format_financial_value(row[0])}; "
                        f"Net income: {format_financial_value(row[1])}"
                    ),
                    "distance": None,
                })

    available = [item for item in results if item["margin"] is not None]
    lines = [f"## Net income margin comparison ({year})", ""]
    for item in results:
        if item["margin"] is None:
            lines.append(f"- **{item['company']}:** Not available (missing revenue or net income)")
        else:
            source = next(
                (src["source_id"] for src in sources if src["company"] == item["company"]),
                None,
            )
            citation = f" [{source}]" if source else ""
            lines.append(f"- **{item['company']}:** **{item['margin']:.2f}%**{citation}")

    if available:
        winner = max(available, key=lambda item: item["margin"])
        lines.extend([
            "",
            f"**Highest net income margin:** {winner['company']} "
            f"at **{winner['margin']:.2f}%**.",
            "",
            "Formula: (Net income ÷ Revenue) × 100.",
            "*Margins are calculated from the revenue and net income values stored in PostgreSQL. "
            "This is a derived calculation, not a separately stored database metric.*",
        ])
    else:
        lines.extend(["", "No comparable margin could be calculated because the required values are missing."])

    return {"answer": "\n".join(lines), "sources": sources}


# ==========================================
# 9. MULTI-COMPANY FINANCIAL COMPARISON
# ==========================================

def get_comparison_answer(
    question: str,
    year: int | None,
) -> dict | None:
    """
    Compare multiple companies using stored PostgreSQL KPIs.
    No LLM calculations are required.
    """

    companies = detect_companies(question)
    metrics = detect_comparison_metrics(question)

    if len(companies) < 2 or not metrics:
        return None

    explanatory_terms = {
        "why", "explain", "reasons", "drivers",
        "trends", "strategy", "strategies",
    }

    if tokenize(question) & explanatory_terms:
        return {
            "answer": (
                "Multi-company comparison currently supports "
                "stored financial metrics. Ask for revenue, "
                "net income, operating income, cash flow, "
                "assets or liabilities."
            ),
            "sources": [],
        }

    years = set(re.findall(r"\b(?:19|20)\d{2}\b", question))

    if len(years) > 1:
        return {
            "answer": (
                "Please compare companies for one financial "
                "year at a time."
            ),
            "sources": [],
        }

    if years:
        year = int(next(iter(years)))

    if year is None:
        return {
            "answer": "Please select a financial year.",
            "sources": [],
        }

    columns = ", ".join(
        metric["column"] for metric in metrics
    )

    query = text(f"""
        SELECT {columns}
        FROM financial_metrics
        WHERE LOWER(company) = LOWER(:company)
          AND year = :year
        ORDER BY created_at DESC, id DESC
        LIMIT 1
    """)

    lines = [
        f"## Financial comparison ({year})",
        "",
    ]

    sources = []

    with get_engine().connect() as connection:
        for company in companies:
            row = connection.execute(
                query,
                {"company": company, "year": year},
            ).fetchone()

            lines.append(f"### {company}")

            if row is None:
                lines.append("- No stored financial metrics found.")
                lines.append("")
                continue

            source_id = f"DB{len(sources) + 1}"
            excerpts = []

            for index, metric in enumerate(metrics):
                value = row[index]

                if value is None or not str(value).strip():
                    lines.append(
                        f"- {metric['label']}: not available"
                    )
                    continue

                formatted = format_financial_value(value)

                lines.append(
                    f"- {metric['label']}: "
                    f"**{formatted}** [{source_id}]"
                )

                excerpts.append(
                    f"{metric['label']}: {formatted}"
                )

            if excerpts:
                sources.append({
                    "source_id": source_id,
                    "company": company,
                    "year": year,
                    "source_file": "PostgreSQL financial_metrics",
                    "excerpt": "; ".join(excerpts),
                    "distance": None,
                })

            lines.append("")

    lines.append(
        "*Source: PostgreSQL financial_metrics. "
        "Values retain their stored units. Compare only "
        "figures reported in the same units.*"
    )

    return {
        "answer": "\n".join(lines),
        "sources": sources,
    }


# ==========================================
# 10. QUALITATIVE INSIGHT LOOKUP
# ==========================================

QUALITATIVE_INSIGHTS = {
    "growth_drivers": {
        "column": "growth_drivers",
        "label": "Top Growth Drivers",
        "keywords": (
            "growth drivers", "growth driver",
            "drivers of growth", "what drove growth",
            "growth opportunities",
        ),
    },
    "risk_factors": {
        "column": "risk_factors",
        "label": "Top Risk Factors",
        "keywords": (
            "risk factors", "risk factor", "main risks",
            "key risks", "major risks", "business risks",
        ),
    },
}


def detect_qualitative_insight(
    question: str,
) -> dict | None:

    normalized = re.sub(
        r"\s+", " ", question.lower()
    ).strip()

    for insight in QUALITATIVE_INSIGHTS.values():
        for keyword in insight["keywords"]:
            if re.search(
                rf"\b{re.escape(keyword)}\b",
                normalized,
            ):
                return insight

    return None


def clean_qualitative_items(
    raw_value: str,
    insight_key: str,
) -> list[str]:

    parts = re.split(
        r"\n+|(?<=[.!?])\s+(?=[A-Z0-9])",
        raw_value,
    )

    items: list[str] = []
    seen = set()

    for part in parts:
        item = re.sub(r"^\s*[-*•]+\s*", "", part).strip()
        item = re.sub(r"^#{1,6}\s*", "", item).strip()
        item = re.sub(r"\*\*(.*?)\*\*", r"\1", item).strip()
        item = item.strip(" \t-–—:;|")

        if not item:
            continue

        heading_prefixes = (
            r"^item\s+\d+[a-z]?\b[.:–—-]*\s*",
            r"^part\s+[ivx]+\b[.:–—-]*\s*",
            r"^quantitative and qualitative disclosures about market risk\s*:?\s*",
            r"^top risk factors\s*:?\s*",
            r"^top growth drivers\s*:?\s*",
            r"^cloud services\s*:\s*",
            r"^product, service and software announcements\s*:\s*",
            r"^significant announcements during fiscal year\s+\d{4}\s*:\s*",
        )

        for pattern in heading_prefixes:
            item = re.sub(
                pattern, "", item, flags=re.IGNORECASE
            ).strip()

        if not item:
            continue

        lowered = re.sub(
            r"\s+", " ", item.lower()
        ).strip()

        if re.match(
            r"^(product, service and software announcements|"
            r"significant announcements during|cloud services|"
            r"item\s+\d+[a-z]?\b|part\s+[ivx]+\b)\s*[:.]?\s*$",
            lowered,
        ):
            continue

        if lowered.startswith((
            "pursuant to the requirements of the securities exchange act",
            "this report has been signed",
            "the following table",
        )):
            continue

        if insight_key == "risk_factors":
            if lowered.startswith((
                "the company records a liability when",
                "to protect against interest rate risk",
                "to protect against this risk",
                "the company uses various strategies to manage these risks",
            )):
                continue

        if insight_key == "growth_drivers":
            if lowered.startswith((
                "concentrations in the available sources of supply",
                "the company uses some custom components",
                "when a component or product uses new technologies",
                "the continued availability of these components",
                "the company’s cloud services",
                "the company's cloud services",
                "the company announces new product, service and software offerings",
                "significant announcements during fiscal year",
                "research and development expense",
                "the growth in r&d expense",
                "r&d expense",
            )):
                continue

        if lowered not in seen:
            seen.add(lowered)
            items.append(item)

    return items


def get_qualitative_insight_answer(
    question: str,
    company: str | None,
    year: int | None,
) -> dict | None:

    insight = detect_qualitative_insight(question)

    if insight is None:
        return None

    if not company or year is None:
        return {
            "answer": "Please select a company and financial year first.",
            "sources": [],
        }

    query = text(f"""
        SELECT {insight['column']}
        FROM financial_metrics
        WHERE LOWER(company) = LOWER(:company)
          AND year = :year
        ORDER BY created_at DESC, id DESC
        LIMIT 1
    """)

    with get_engine().connect() as connection:
        row = connection.execute(
            query,
            {"company": company, "year": year},
        ).fetchone()

    if row is None or row[0] is None or not str(row[0]).strip():
        return {
            "answer": (
                f"No saved {insight['label'].lower()} were found "
                f"for {company} ({year}) in PostgreSQL. "
                "I won't substitute unrelated annual-report passages."
            ),
            "sources": [],
        }

    raw_value = str(row[0]).strip()

    items = clean_qualitative_items(
        raw_value,
        insight_key=insight["column"],
    )

    if not items:
        return {
            "answer": (
                f"Saved text exists for {insight['label'].lower()} "
                f"for {company} ({year}), but no clear items remain "
                "after cleaning. The stored source needs review."
            ),
            "sources": [{
                "source_id": "DB1",
                "company": company,
                "year": year,
                "source_file": (
                    f"PostgreSQL financial_metrics.{insight['column']}"
                ),
                "excerpt": raw_value[:600],
                "distance": None,
            }],
        }

    answer_lines = [
        f"## {insight['label']}",
        "",
    ]

    answer_lines.extend(
        f"- {item} [DB1]" for item in items
    )

    answer_lines.extend([
        "",
        f"*Source: PostgreSQL financial_metrics.{insight['column']}; "
        f"saved extracted insights for {company} ({year}).*",
    ])

    return {
        "answer": "\n".join(answer_lines),
        "sources": [{
            "source_id": "DB1",
            "company": company,
            "year": year,
            "source_file": (
                f"PostgreSQL financial_metrics.{insight['column']}"
            ),
            "excerpt": "\n".join(items)[:600],
            "distance": None,
        }],
    }


# ==========================================
# 11. RISK DETECTION
# ==========================================

RISK_TERMS = {
    "risk", "risks", "competition", "competitive",
    "regulatory", "regulation", "supply", "supplier",
    "suppliers", "geopolitical", "economic",
    "macroeconomic", "cybersecurity", "privacy",
    "security", "litigation", "legal", "lawsuit",
    "foreign", "exchange", "currency", "market",
    "disruption", "dependency", "dependence",
    "uncertainty", "uncertainties", "operations",
    "intellectual", "property", "threat", "threats",
    "challenge", "challenges", "exposure",
    "exposures", "shortage", "shortages",
}

STRONG_RISK_PHRASES = {
    "could adversely affect": 8,
    "may adversely affect": 8,
    "material adverse effect": 8,
    "materially adversely affect": 8,
    "adversely affect": 6,
    "risk factors": 7,
    "foreign exchange rate risk": 7,
    "foreign exchange risk": 7,
    "interest rate risk": 6,
    "limited sources of supply": 8,
    "single or limited sources": 8,
    "single source": 6,
    "component shortages": 7,
    "supply chain disruption": 7,
    "business interruption": 6,
    "data security breach": 7,
    "cybersecurity incident": 7,
    "intellectual property infringement": 6,
    "legal proceedings": 5,
    "government investigations": 5,
    "regulatory changes": 5,
    "geopolitical tensions": 5,
    "currency fluctuations": 5,
    "foreign currencies": 4,
    "manufacturing disruptions": 6,
    "supplier concentration": 6,
    "product quality issues": 5,
    "economic uncertainty": 4,
    "macroeconomic conditions": 3,
    "competitive pressures": 4,
    "highly competitive": 4,
    "dependence on": 3,
    "rely on third parties": 4,
    "third-party suppliers": 4,
    "availability of materials": 5,
    "availability of components": 5,
}

RISK_CONTEXT_TERMS = {
    "risk", "exposure", "adverse", "affect",
    "uncertainty", "disruption", "shortage",
    "competition", "competitive", "supplier",
    "supply", "regulatory", "litigation",
    "currency", "foreign", "exchange",
    "cybersecurity", "privacy", "security",
    "geopolitical", "manufacturing", "dependence",
    "dependency", "threat", "lawsuit",
    "intellectual", "property", "government",
    "investigation", "materially",
}

STOP_WORDS = {
    "what", "which", "when", "where", "who", "why",
    "how", "the", "and", "for", "from", "with",
    "that", "this", "are", "was", "were", "has",
    "have", "had", "does", "did", "can", "could",
    "would", "should", "their", "there", "about",
    "into", "during", "2024", "2023", "company",
    "companies", "business", "major",
}

BOILERPLATE_PHRASES = [
    "indicate by check mark",
    "commission file number",
    "exact name of registrant",
    "documents incorporated by reference",
    "securities registered pursuant",
    "table of contents",
    "forward-looking statements can also be identified",
    "not guarantees of future performance",
    "fiscal years 2024 and 2022 spanned",
    "pursuant to the requirements of the securities exchange act",
    "has been signed below by the following persons",
    "on behalf of the registrant",
    "name /s/",
]


def is_risk_question(question: str) -> bool:
    return bool(tokenize(question) & RISK_TERMS)


# ==========================================
# 12. TEXT CLEANING
# ==========================================

def clean_document_text(text: str) -> str:
    cleaned_lines = []

    for line in text.splitlines():
        line = line.strip()

        if not line:
            continue

        if line.startswith("|") and "|" in line[1:]:
            continue

        if re.fullmatch(r"[-|:\s]+", line):
            continue

        if re.fullmatch(r"\d{1,4}", line):
            continue

        line = re.sub(
            r"<br\s*/?>", " ", line, flags=re.IGNORECASE
        )
        line = re.sub(r"^#{1,6}\s*", "", line)
        line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
        line = re.sub(r"__(.*?)__", r"\1", line)
        line = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\1", line)
        line = re.sub(r"(?<!_)_([^_]+)_(?!_)", r"\1", line)
        line = line.replace("`", "")
        line = re.sub(r"\s+", " ", line).strip()

        if line:
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def is_table_heavy(content: str) -> bool:
    lines = content.splitlines()

    if not lines:
        return False

    table_lines = sum(
        1 for line in lines
        if line.strip().startswith("|")
    )

    if table_lines >= 3 and table_lines / len(lines) >= 0.4:
        return True

    pipe_count = content.count("|")

    return bool(content) and pipe_count / len(content) > 0.08


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    return re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)


def contains_boilerplate(text: str) -> bool:
    lowered = text.lower()
    return any(
        phrase in lowered for phrase in BOILERPLATE_PHRASES
    )


# ==========================================
# 13. SEARCH QUERY GENERATION
# ==========================================

def build_search_queries(
    question: str,
    company: str | None = None,
) -> list[str]:

    queries = [question]
    company_name = company or "the company"

    if is_risk_question(question):
        queries.extend([
            f"{company_name} Item 1A Risk Factors",
            (
                f"{company_name} risks that may adversely affect "
                "business operations"
            ),
            (
                f"{company_name} supply chain suppliers manufacturing "
                "component shortages business risks"
            ),
            (
                f"{company_name} foreign exchange currency interest "
                "rate market risk exposure"
            ),
            (
                f"{company_name} regulatory legal litigation competition "
                "cybersecurity privacy risks"
            ),
        ])

    return list(dict.fromkeys(queries))


# ==========================================
# 14. PASSAGE SCORING
# ==========================================

def calculate_passage_scores(
    content: str,
    question: str,
) -> tuple[int, int]:

    lowered = content.lower()
    risk_score = 0

    if is_risk_question(question):
        for phrase, weight in STRONG_RISK_PHRASES.items():
            if phrase in lowered:
                risk_score += weight

        if "item 1a" in lowered or "risk factors" in lowered:
            risk_score += 5

    question_terms = {
        term for term in tokenize(question)
        if term not in STOP_WORDS
    }

    overlap_score = len(
        question_terms & tokenize(lowered)
    )

    if contains_boilerplate(lowered):
        risk_score = max(0, risk_score - 8)

    if len(lowered.split()) < 35:
        risk_score = max(0, risk_score - 5)

    return risk_score, overlap_score


# ==========================================
# 15. DOCUMENT RETRIEVAL
# ==========================================

def retrieve_sources(
    question: str,
    company: str | None = None,
    year: int | None = None,
) -> list[dict]:

    search_queries = build_search_queries(question, company)
    document_pool = {}

    for search_query in search_queries:
        documents = retriever.invoke(
            query=search_query,
            company=company,
            year=year,
            top_k=CANDIDATE_K,
        )

        for rank, document in enumerate(documents, start=1):
            raw_content = document.page_content or ""

            if not raw_content.strip():
                continue

            if is_table_heavy(raw_content):
                continue

            content = clean_document_text(raw_content)

            if not content or contains_boilerplate(content):
                continue

            content_hash = hashlib.sha256(
                content.lower().encode("utf-8")
            ).hexdigest()

            if content_hash not in document_pool:
                risk_score, overlap_score = calculate_passage_scores(
                    content, question
                )

                document_pool[content_hash] = {
                    "document": document,
                    "content": content,
                    "risk_score": risk_score,
                    "overlap_score": overlap_score,
                    "rrf_score": 0.0,
                    "distances": [],
                }

            item = document_pool[content_hash]
            item["rrf_score"] += 1.0 / (RRF_K + rank)

            distance = document.metadata.get("_retrieval_distance")

            if distance is not None:
                item["distances"].append(float(distance))

    if is_risk_question(question):
        ranked_documents = sorted(
            document_pool.values(),
            key=lambda item: (
                item["risk_score"],
                item["overlap_score"],
                item["rrf_score"],
            ),
            reverse=True,
        )

        relevant_documents = [
            item for item in ranked_documents
            if item["risk_score"] >= 3
        ]

        if relevant_documents:
            ranked_documents = relevant_documents

    else:
        ranked_documents = sorted(
            document_pool.values(),
            key=lambda item: (
                item["overlap_score"],
                item["rrf_score"],
            ),
            reverse=True,
        )

    selected_documents = ranked_documents[:TOP_K]
    sources = []

    for index, item in enumerate(selected_documents, start=1):
        metadata = item["document"].metadata or {}

        distance = (
            min(item["distances"])
            if item["distances"]
            else None
        )

        sources.append({
            "source_id": f"S{index}",
            "company": metadata.get("company", "Unknown"),
            "year": metadata.get("year", "Unknown"),
            "source_file": metadata.get("source_file", "Unknown"),
            "content": item["content"],
            "risk_score": item["risk_score"],
            "overlap_score": item["overlap_score"],
            "rrf_score": item["rrf_score"],
            "distance": distance,
        })

    print("\n========== RETRIEVAL RESULTS ==========")
    print(f"Search queries: {len(search_queries)}")
    print(f"Unique passages: {len(document_pool)}")
    print(f"Selected passages: {len(sources)}")

    for source in sources:
        print(
            f"{source['source_id']} | "
            f"Risk={source['risk_score']} | "
            f"Overlap={source['overlap_score']} | "
            f"Distance={source['distance']}"
        )

    print("=======================================\n")

    return sources


# ==========================================
# 16. EVIDENCE EXTRACTION
# ==========================================

def score_risk_sentence(sentence: str) -> int:
    lowered = sentence.lower()
    score = 0

    for phrase, weight in STRONG_RISK_PHRASES.items():
        if phrase in lowered:
            score += weight

    score += len(
        tokenize(lowered) & RISK_CONTEXT_TERMS
    )

    return score


def build_evidence_fallback(
    sources: list[dict],
    risk_question: bool,
    question: str,
) -> str:

    question_terms = {
        term for term in tokenize(question)
        if term not in STOP_WORDS
    }

    evidence = []

    for source in sources:
        sentences = split_sentences(source["content"])

        for sentence in sentences:
            sentence = sentence.strip()
            word_count = len(sentence.split())

            if word_count < 12 or word_count > 65:
                continue

            if contains_boilerplate(sentence):
                continue

            sentence_terms = tokenize(sentence)
            overlap_score = len(
                question_terms & sentence_terms
            )

            if risk_question:
                risk_score = score_risk_sentence(sentence)

                if risk_score < 4:
                    continue

                relevance_score = risk_score * 3 + overlap_score

            else:
                if overlap_score < 2:
                    continue

                relevance_score = overlap_score

            evidence.append({
                "sentence": sentence,
                "source_id": source["source_id"],
                "score": relevance_score,
            })

    evidence.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    selected = []
    seen = set()

    for item in evidence:
        normalized = re.sub(
            r"\W+", " ", item["sentence"].lower()
        ).strip()

        if normalized in seen:
            continue

        seen.add(normalized)
        selected.append(item)

        if len(selected) >= 4:
            break

    if not selected:
        return (
            "The retrieved annual report passages do not contain "
            "enough clearly relevant evidence to answer this "
            "question reliably. Try a more specific question."
        )

    lines = [
        "## Answer",
        "",
        "The retrieved annual report evidence identifies "
        "the following relevant disclosures:",
        "",
        "## Key Findings",
    ]

    for item in selected:
        lines.append(
            f"- {item['sentence']} [{item['source_id']}]"
        )

    lines.append(
        "\n*Findings are extracted from the retrieved annual "
        "report passages. They are not an independent assessment "
        "of the likelihood or severity of each risk.*"
    )

    return "\n".join(lines)


# ==========================================
# 17. CITATION VALIDATION
# ==========================================

def validate_answer_citations(
    answer: str,
    sources: list[dict],
) -> bool:

    valid_ids = {
        source["source_id"] for source in sources
    }

    cited_ids = re.findall(r"\[(S\d+)\]", answer)

    if not cited_ids:
        return False

    if any(
        source_id not in valid_ids
        for source_id in cited_ids
    ):
        return False

    answer_lines = [
        line.strip()
        for line in answer.splitlines()
        if line.strip()
    ]

    for line in answer_lines:
        if line.startswith("#") or line.startswith("*"):
            continue

        if not re.search(r"\[(S\d+)\]", line):
            return False

    return True


# ==========================================
# 18. ANSWER GENERATION
# ==========================================

def generate_answer(
    question: str,
    sources: list[dict],
) -> str:

    risk_question = is_risk_question(question)

    # Use extracted evidence for complex risk disclosures.
    if risk_question:
        return build_evidence_fallback(
            sources=sources,
            risk_question=True,
            question=question,
        )

    context_parts = []

    for source in sources:
        context_parts.append(
            f"""
[{source['source_id']}]
Company: {source['company']}
Year: {source['year']}

Evidence:
{source['content'][:1200]}
"""
        )

    context = "\n".join(context_parts)

    prompt = f"""
You are INVESTIQ, a financial research assistant.

Answer using ONLY the annual report evidence below.

QUESTION:
{question}

EVIDENCE:
{context}

RULES:
1. Use only explicitly supported information.
2. Never invent facts or figures.
3. Do not use outside knowledge.
4. Every factual statement needs a citation.
5. Use only supplied source IDs.
6. Do not invent citations.
7. Keep the answer concise.
8. If evidence is insufficient, say so.

Return a direct answer with citations.
"""

    response = llm.invoke(prompt)
    answer = response.content

    if not isinstance(answer, str):
        answer = str(answer)

    answer = answer.strip()

    print("\n========== RAW LLM ANSWER ==========")
    print(repr(answer))
    print("====================================\n")

    if not validate_answer_citations(answer, sources):
        print("Citation validation failed. Using evidence fallback.")

        return build_evidence_fallback(
            sources=sources,
            risk_question=False,
            question=question,
        )

    return answer



def is_risk_impact_followup(question: str) -> bool:
    normalized = question.lower()
    asks_impact = any(term in normalized for term in (
        "affect", "impact", "influence", "financial performance",
        "earnings", "profitability", "business performance",
    ))
    refers_to_risks = any(term in normalized for term in (
        "these risks", "those risks", "the risks", "these risk factors",
        "those risk factors", "risk factors",
    ))
    return asks_impact and refers_to_risks


def get_risk_impact_answer(
    company: str | None,
    year: int | None,
) -> dict | None:
    """Explain plausible financial channels from saved annual-report risk disclosures."""

    if not company or year is None:
        return {
            "answer": "Please select the company and financial year whose risks you want analysed.",
            "sources": [],
        }

    query = text("""
        SELECT risk_factors
        FROM financial_metrics
        WHERE LOWER(company) = LOWER(:company)
          AND year = :year
        ORDER BY created_at DESC, id DESC
        LIMIT 1
    """)
    with get_engine().connect() as connection:
        row = connection.execute(
            query, {"company": company, "year": year}
        ).fetchone()

    if row is None or not row[0] or not str(row[0]).strip():
        return {
            "answer": f"No saved risk-factor disclosures were found for {company} ({year}).",
            "sources": [],
        }

    risk_text = str(row[0])
    lowered = risk_text.lower()
    findings = []

    if "competition" in lowered or "competitive" in lowered:
        findings.append(
            "**Competition:** Aggressive pricing and pressure to keep products attractive "
            "could reduce selling prices or gross margins. If competitors take market share, "
            "revenue growth could also weaken."
        )
    if any(term in lowered for term in ("macroeconomic", "inflation", "interest rates", "currency fluctuations")):
        findings.append(
            "**Macroeconomic conditions:** Weaker consumer or business demand could slow sales, "
            "while inflation and higher operating costs could put pressure on margins. "
            "Currency movements may also affect the value of overseas sales when reported in U.S. dollars."
        )
    if any(term in lowered for term in ("legal", "contingencies", "litigation", "claims")):
        findings.append(
            "**Legal and other contingencies:** Legal defence costs, settlements, penalties, or "
            "unfavourable outcomes could increase expenses and create uncertainty around future cash flows."
        )
    if any(term in lowered for term in ("interest rate", "term debt", "investment portfolio")):
        findings.append(
            "**Interest-rate exposure:** Higher rates may increase interest expense on debt and "
            "reduce the fair value of some investments, potentially affecting expenses and reported earnings."
        )
    if any(term in lowered for term in ("foreign exchange", "foreign currency", "cross-currency")):
        findings.append(
            "**Foreign-exchange exposure:** Exchange-rate movements can change the reported value "
            "of foreign-currency revenue, expenses, assets, and liabilities. Hedging can reduce some "
            "exposure but does not necessarily eliminate it."
        )
    if any(term in lowered for term in ("supplier", "supply chain", "component", "shortage", "manufacturing")):
        findings.append(
            "**Supply and manufacturing risks:** Component shortages or production interruptions "
            "could delay shipments, increase sourcing costs, and cause lost or deferred sales."
        )

    if not findings:
        findings.append(
            "The saved disclosure identifies business risks, but the stored text does not provide "
            "enough detail to map them confidently to specific financial effects."
        )

    answer_lines = [
        f"## Potential financial impact of {company}'s risks ({year})",
        "",
        "The saved annual-report risk disclosures identify exposures that could affect financial performance through these channels:",
        "",
    ]
    answer_lines.extend(f"- {finding} [DB1]" for finding in findings)
    answer_lines.extend([
        "",
        "**Interpretation:** These are potential cause-and-effect channels based on the disclosed risks, "
        "not evidence that the impacts occurred or a quantified forecast. The stored risk disclosures "
        "do not provide estimates of their financial impact.",
        "",
        f"*Source: PostgreSQL financial_metrics.risk_factors for {company} ({year}).*",
    ])

    return {
        "answer": "\n".join(answer_lines),
        "sources": [{
            "source_id": "DB1",
            "company": company,
            "year": year,
            "source_file": "PostgreSQL financial_metrics.risk_factors",
            "excerpt": risk_text[:600],
            "distance": None,
        }],
    }


# ==========================================
# 19. CHAT API ENDPOINT
# ==========================================

@router.post("/chat")
def chat_with_documents(request: ChatRequest):
    try:
        question = request.question.strip()

        if not question:
            raise HTTPException(
                status_code=400,
                detail="Please enter a question.",
            )

        history = get_conversation_history(
            request.conversation_id
        )

        contextual_question = build_contextual_question(
            question, history
        )

        # Explicit company names take priority over the UI selection.
        named_companies = detect_companies(question)
        previous_turn = history[-1] if history else {}

        company = (
            named_companies[0]
            if len(named_companies) == 1
            else request.company or previous_turn.get("company")
        )
        year = request.year or previous_turn.get("year")

        # 1. Deterministic derived KPI: net income margin.
        result = get_net_income_margin_comparison(question, year)

        # 2. Explain the financial implications of previously identified risks.
        if result is None and is_risk_impact_followup(question):
            result = get_risk_impact_answer(company, year)

        # 3. Multi-company comparison.
        if result is None:
            result = get_comparison_answer(question, year)

        # 4. Single-company financial KPI lookup.
        if result is None:
            result = get_financial_metric_answer(
                question=question,
                company=company,
                year=year,
            )

        # 5. Saved qualitative insights.
        if result is None:
            result = get_qualitative_insight_answer(
                question=question,
                company=company,
                year=year,
            )

        # 6. General RAG retrieval and LLM answer.
        if result is None:
            sources = retrieve_sources(
                question=contextual_question,
                company=company,
                year=year,
            )

            if not sources:
                result = {
                    "answer": (
                        "No relevant passages were found in the "
                        "selected annual report. Try asking with "
                        "a more specific topic or financial term."
                    ),
                    "sources": [],
                }

            else:
                answer = generate_answer(
                    question=contextual_question,
                    sources=sources,
                )

                response_sources = [
                    {
                        "source_id": source["source_id"],
                        "company": source["company"],
                        "year": source["year"],
                        "source_file": source["source_file"],
                        "excerpt": source["content"][:600],
                        "distance": source["distance"],
                    }
                    for source in sources
                ]

                result = {
                    "answer": answer,
                    "sources": response_sources,
                }

        save_conversation_turn(
            conversation_id=request.conversation_id,
            question=question,
            answer=result["answer"],
            company=company,
            year=year,
        )

        result["conversation_id"] = request.conversation_id

        return result

    except HTTPException:
        raise

    except Exception as error:
        print(f"AI Research error: {error}")

        raise HTTPException(
            status_code=503,
            detail=(
                "AI Research is temporarily unavailable. "
                "Check whether Ollama is running, the required "
                "models are installed, and PostgreSQL is accessible."
            ),
        ) from error


# ==========================================
# 20. CLEAR CHAT ENDPOINT
# ==========================================

@router.post("/chat/clear")
def clear_chat(request: ClearChatRequest):

    with CONVERSATION_LOCK:
        CONVERSATION_HISTORY.pop(
            request.conversation_id, None
        )

    return {
        "status": "cleared",
        "conversation_id": request.conversation_id,
    }