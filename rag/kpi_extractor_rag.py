import re
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, ConfigDict

from vectorstore.chroma_store import Retriever


# =========================================================
# 1. FINANCIAL KPI MODEL
# =========================================================

class FinancialMetrics(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    revenue: Optional[str] = Field(default=None, alias="Revenue")
    net_income: Optional[str] = Field(default=None, alias="Net Income")
    operating_income: Optional[str] = Field(default=None, alias="Operating Income")
    cash_flow: Optional[str] = Field(
        default=None, alias="Cash Flow from Operating Activities"
    )
    total_assets: Optional[str] = Field(default=None, alias="Total Assets")
    total_liabilities: Optional[str] = Field(default=None, alias="Total Liabilities")


# =========================================================
# 2. PATH CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MARKDOWN_DIR = PROJECT_ROOT / "data" / "markdown"


def load_markdown_report(company: str, year: int) -> str:
    """Load a company's annual report converted to Markdown."""
    expected_file = MARKDOWN_DIR / f"{year}_{company}.md"

    if expected_file.exists():
        return expected_file.read_text(encoding="utf-8")

    def normalize(value: str) -> str:
        return re.sub(r"[^a-z0-9]", "", value.casefold())

    target = normalize(company)

    for file_path in MARKDOWN_DIR.glob(f"{year}_*.md"):
        actual_company = file_path.stem[len(str(year)) + 1:]
        if normalize(actual_company) == target:
            return file_path.read_text(encoding="utf-8")

    raise FileNotFoundError(f"Markdown report not found for {company} ({year}).")


# =========================================================
# 3. MARKDOWN CLEANING
# =========================================================

def clean_text(text: str) -> str:
    """Remove Markdown formatting while preserving report wording."""
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"^\s*#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"__(.*?)__", r"\1", text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.*?)\*(?!\*)", r"\1", text)
    text = re.sub(r"(?<!_)_(?!_)(.*?)_(?!_)", r"\1", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_for_comparison(text: str) -> str:
    text = clean_text(text).casefold()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# =========================================================
# 4. PARAGRAPH EXTRACTION
# =========================================================

def extract_paragraphs(markdown: str) -> list[tuple[str, str]]:
    """Return report paragraphs with their nearest Markdown heading."""
    paragraphs: list[tuple[str, str]] = []
    current_heading = "General Report"
    buffer: list[str] = []

    def save_paragraph() -> None:
        nonlocal buffer
        if not buffer:
            return

        raw = " ".join(buffer).strip()
        buffer = []
        cleaned = clean_text(raw)

        if len(cleaned) < 80:
            return
        if cleaned.count("|") >= 2:
            return
        if re.fullmatch(r"[\d\s.,$%()\-–—]+", cleaned):
            return

        paragraphs.append((current_heading, cleaned))

    for line in markdown.splitlines():
        stripped = line.strip()

        if not stripped:
            save_paragraph()
            continue

        heading_match = re.match(r"^#{1,6}\s+(.+)$", stripped)
        if heading_match:
            save_paragraph()
            current_heading = clean_text(heading_match.group(1))
            continue

        if stripped.startswith("|"):
            continue

        buffer.append(stripped)

    save_paragraph()
    return paragraphs


# =========================================================
# 5. QUALITATIVE EXTRACTION RULES
# =========================================================

# Broad candidate terms. A match here only makes a paragraph eligible;
# the evidence and exclusion rules below decide whether it is selected.

RISK_TERMS = [
    "risk", "risks", "uncertainty", "uncertain", "adversely affect",
    "adverse impact", "could negatively affect", "could materially impact",
    "competition", "competitive pressure", "cybersecurity", "cyber attack",
    "data breach", "privacy", "regulatory", "regulation", "litigation",
    "lawsuit", "supply chain", "supplier", "geopolitical", "economic downturn",
    "recession", "inflation", "disruption", "dependency", "dependence",
    "shortage", "climate change", "security threat", "security breach",
    "failure", "volatility", "exposure", "liability", "intellectual property",
    "product recall", "interest rates", "currency fluctuations", "macroeconomic",
    "price competition", "downward pressure", "labor shortages",
    "component constraints", "manufacturing uncertainties", "unfavorable outcome",
    "loss contingency", "credit risk", "market risk", "foreign exchange",
    "warranty", "warranties", "tax positions", "tax settlement",
]

GROWTH_TERMS = [
    "growth", "growth driver", "growth opportunity", "growth opportunities",
    "opportunity", "opportunities", "increase in revenue", "revenue increased",
    "revenue growth", "sales increased", "sales growth", "customer demand",
    "increased demand", "market opportunity", "market expansion", "market share",
    "new product launch", "product launch", "new products", "new services",
    "product innovation", "service innovation", "innovation", "artificial intelligence",
    "generative ai", "cloud growth", "cloud offerings", "subscription growth",
    "customer adoption", "user growth", "monthly active users",
    "commercialization", "digital transformation", "automation",
    "platform expansion", "product portfolio", "new technology",
    "capacity expansion", "production capacity", "increased production",
    "production efficiency", "increased production rate", "revenue per user",
    "customer engagement", "new markets", "services net sales increased",
    "deployments", "megapack", "powerwall",
]

RISK_EVIDENCE_PHRASES = [
    "could materially impact", "could adversely affect", "may adversely affect",
    "may negatively affect", "subject to uncertainties", "significant uncertainty",
    "material adverse impact", "downward pressure", "competitive pressure",
    "labor shortages", "component constraints", "supply chain disruption",
    "cyber attack", "data breach", "foreign exchange rate risk",
    "interest rate risk", "market risk", "credit risk", "loss contingency",
    "legal proceedings", "adverse outcomes", "product recalls", "warranty claims",
    "outcome is inherently uncertain", "outcomes are inherently uncertain",
    "ultimate tax settlement is uncertain", "tax positions", "tax authorities",
    "more likely than not", "not be fully sustained", "residual value guarantee",
    "guarantee liability", "manufacturing operations", "price competition",
    "short product life cycles", "rapid adoption of technological advancements",
]

GROWTH_EVIDENCE_PHRASES = [
    "revenue increased", "revenue grew", "sales increased", "sales grew",
    "increased by", "up year-over-year", "up year over year",
    "monthly active users", "customer adoption", "customer demand",
    "increased demand", "cloud services revenue", "subscription growth",
    "market share", "product launch", "business expansion",
    "deployment increased", "deployments increased", "increased deployments",
    "grew ", "growth in", "capacity for manufacturing", "growing our manufacturing",
    "ramping the production", "increasing production rate",
    "revenue per user", "net sales increased", "revenue increased",
]

GROWTH_EXCLUSION_PHRASES = [
    "r&d expense", "research and development expense",
    "research and development costs", "research and development expenses",
    "expenses increased", "expense increased", "costs increased",
    "donated and discounted technology", "nonprofits", "trained and certified",
    "skilling initiatives", "regulatory credits",
    "only one source", "custom components", "supplier's yields",
    "suppliers' yields", "initial capacity constraints",
    "availability of these components",
]

RISK_EXCLUSION_PHRASES = [
    "automotive regulatory credits",
    "revenue from automotive regulatory credits",
    "directly related to our new vehicle production",
    "cash, cash equivalents, and short-term investments totaled",
    "cash and cash equivalents totaled",
    "we currently expect our capital expenditures",
    "capital expenditures to support our projects",
]

# Heading labels are used only as supporting evidence, never as the sole
# reason to classify a paragraph.
RISK_HEADING_TERMS = [
    "risk", "uncertaint", "competition", "legal", "cybersecurity",
    "security", "macroeconomic", "economic conditions", "contingencies",
    "market risk", "warranties", "supply chain",
]
GROWTH_HEADING_TERMS = [
    "growth", "opportunit", "strategy", "strategic", "innovation",
    "business outlook", "market expansion", "product development",
    "digital", "cloud", "services", "automotive—production",
]


# =========================================================
# 6. QUALITATIVE CLASSIFICATION AND DEDUPLICATION
# =========================================================

def count_matching_terms(text: str, terms: list[str]) -> int:
    """Count distinct keyword matches in a passage."""
    text = text.casefold()
    return sum(1 for term in terms if term in text)


def score_paragraph(
    heading: str,
    paragraph: str,
    terms: list[str],
    category: str,
) -> int:
    """Score a paragraph using its content; headings provide a small bonus."""
    heading_lower = heading.casefold()
    paragraph_lower = paragraph.casefold()
    score = count_matching_terms(paragraph_lower, terms)

    if category == "risk":
        if any(term in heading_lower for term in RISK_HEADING_TERMS):
            score += 2
        score += 4 * count_matching_terms(paragraph_lower, RISK_EVIDENCE_PHRASES)
    else:
        if any(term in heading_lower for term in GROWTH_HEADING_TERMS):
            score += 1
        score += 4 * count_matching_terms(paragraph_lower, GROWTH_EVIDENCE_PHRASES)

    if len(paragraph) > 250:
        score += 1
    return score


def make_source_excerpt(paragraph: str, max_chars: int = 650) -> str:
    """Return source sentences without inventing or paraphrasing."""
    sentences = re.split(r"(?<=[.!?])\s+", paragraph.strip())
    selected: list[str] = []

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        proposed = " ".join(selected + [sentence])
        if len(proposed) <= max_chars:
            selected.append(sentence)
            continue
        if not selected:
            clipped = sentence[:max_chars].rsplit(" ", 1)[0]
            return clipped.rstrip(" ,;:") + "..."
        break

    return " ".join(selected)


def infer_finding_label(heading: str, paragraph: str, category: str) -> str:
    """Choose a meaningful label from the paragraph's actual subject."""
    text = paragraph.casefold()
    heading_lower = heading.casefold()

    if category == "risk":
        if any(term in text for term in ["tax positions", "tax settlement", "tax authorities"]):
            return "Tax Risk"
        if any(term in text for term in ["foreign exchange", "currency fluctuations"]):
            return "Foreign Exchange Risk"
        if any(term in text for term in ["interest rate", "interest rates"]):
            return "Interest Rate Risk"
        if any(term in text for term in ["supplier", "supply chain", "custom components", "component constraints"]):
            return "Supply Chain Risk"
        if any(term in text for term in [
            "legal proceedings", "litigation", "loss contingency",
            "claims and suits", "legal liabilities", "legal claims",
        ]):
            return "Legal and Other Contingencies"
        if any(term in text for term in ["competition", "competitive pressure", "price competition"]):
            return "Competition"
        if "gross margins" in text and any(
            term in text for term in ["volatility", "downward pressure", "future gross margins"]
        ):
            return "Gross Margin Volatility"
        if any(term in text for term in [
            "warranty reserve", "warranty claims", "warranty costs",
            "warranties and recalls", "warranty obligations",
        ]):
            return "Warranty Risk"
        if "residual value guarantee" in text or "guarantee liability" in text:
            return "Residual Value Guarantee Risk"
        if any(term in text for term in ["labor shortages", "manufacturing operations", "ramping manufacturing"]):
            return "Manufacturing and Production Risk"
        if any(term in text for term in ["cybersecurity", "cyber attack", "data breach"]):
            return "Cybersecurity Risk"
        if "automotive—demand" in heading_lower or "demand, sales" in heading_lower:
            return "Business and Demand Risk"
        if heading and heading != "General Report":
            return heading
        return "Business Risk"

    # Growth labels should describe the commercial result, not a generic
    # section heading such as "Liquidity and Capital Resources".
    if "azure" in text or "intelligent cloud" in heading_lower:
        return "Intelligent Cloud"
    if "office 365" in text or "office commercial" in text:
        return "Office Commercial"
    if "dynamics" in text:
        return "Dynamics"
    if "power platform" in text:
        return "Power Platform"
    if "windows revenue" in text:
        return "Windows"
    if "services net sales" in text or "services and other revenue" in text:
        return "Services"
    if "energy generation and storage" in text or "megapack" in text or "powerwall" in text:
        return "Energy Generation and Storage"
    if "automotive—production" in heading_lower or "manufacturing capacity" in text:
        return "Automotive Production"
    if "app store" in text or "cloud services" in text or "advertising" in text:
        return "Services"
    if heading and heading != "General Report":
        return heading
    return "Business Growth"


def _is_qualifying_risk(heading: str, paragraph: str) -> bool:
    text = paragraph.casefold()

    if any(phrase in text for phrase in RISK_EXCLUSION_PHRASES):
        return False

    # Derivative hedge mechanics are not, by themselves, evidence that the
    # exposure caused or may cause an adverse business/financial outcome.
    if (
        "to manage foreign exchange rate risk" in text
        and "cross-currency swaps" in text
        and "effectively convert" in text
        and "negatively affect" not in text
        and "adverse" not in text
    ):
        return False

    # Stock-compensation valuation paragraphs can mention a risk-free rate
    # without describing the company's interest-rate exposure.
    if (
        ("risk-free interest rate" in text or "risk free interest rate" in text)
        and ("rsu" in text or "employee grants" in text or "grant's expected life" in text)
    ):
        return False

    # Routine purchase-price allocation/accounting estimates are not
    # automatically business risks without a stated adverse exposure.
    if (
        "business combinations" in text
        and "valuation of intangible assets" in text
        and "material adverse impact" not in text
        and "could materially impact" not in text
    ):
        return False

    # Supplier concentration is a risk, not a growth driver.
    if any(term in text for term in [
        "only one source", "custom components", "supplier's yields",
        "suppliers' yields", "initial capacity constraints",
        "availability of these components",
    ]):
        return True

    # Do not accept broad accounting/liquidity descriptions as risks.
    if any(term in text for term in [
        "cash, cash equivalents, and short-term investments totaled",
        "short-term investments are primarily intended to facilitate liquidity",
    ]):
        return False

    evidence = any(phrase in text for phrase in RISK_EVIDENCE_PHRASES)
    explicit_risk = any(term in text for term in [
        "risk", "uncertain", "uncertainty", "adverse", "shortage",
        "competition", "litigation", "recall", "warranty",
        "subject to uncertainties", "component constraints",
        "foreign exchange", "interest rates", "tax positions",
        "tax settlement", "residual value guarantee",
    ])

    # "Subject to" by itself is too broad; require a risk-related context.
    if "subject to" in text and not any(term in text for term in [
        "uncertaint", "risk", "constraints", "shortage", "adverse",
    ]):
        return evidence or explicit_risk

    return evidence or explicit_risk


def _is_qualifying_growth(heading: str, paragraph: str) -> bool:
    text = paragraph.casefold()
    heading_lower = heading.casefold()

    if any(phrase in text for phrase in GROWTH_EXCLUSION_PHRASES):
        return False

    # Funding and planned capex are not growth results by themselves.
    if any(term in text for term in [
        "we expect to continue to generate net positive operating cash flow",
        "the cash we generate from our core operations enables us to fund",
        "capital expenditures",
        "expected capital expenditures",
    ]):
        return False

    # Do not classify supply constraints as growth just because "capacity"
    # or "production" appears in the paragraph.
    if any(term in text for term in [
        "only one source", "custom components", "supplier's yields",
        "suppliers' yields", "initial capacity constraints",
        "availability of these components",
    ]):
        return False

    # Regional revenue paragraphs are valid facts but duplicate broad segment
    # growth. Keep the Services result instead of each geography.
    if any(region in heading_lower for region in [
        "americas", "europe", "greater china", "japan",
        "rest of asia pacific", "asia pacific",
    ]):
        return False

    return any(phrase in text for phrase in GROWTH_EVIDENCE_PHRASES)


def _similarity_key(text: str) -> str:
    """Normalize text and remove common legal boilerplate for deduplication."""
    normalized = normalize_for_comparison(text)
    normalized = re.sub(
        r"\b(the company|we|our|us|management|in the ordinary course of business)\b",
        " ",
        normalized,
    )
    return re.sub(r"\s+", " ", normalized).strip()


def _is_near_duplicate(candidate: str, existing: list[str]) -> bool:
    """Conservative token-overlap check for repeated report passages."""
    candidate_tokens = set(_similarity_key(candidate).split())
    if len(candidate_tokens) < 8:
        return False

    for item in existing:
        existing_tokens = set(_similarity_key(item).split())
        if not existing_tokens:
            continue
        overlap = len(candidate_tokens & existing_tokens) / min(
            len(candidate_tokens), len(existing_tokens)
        )
        if overlap >= 0.72:
            return True

    return False


def select_qualitative_findings(
    paragraphs: list[tuple[str, str]],
    terms: list[str],
    category: str,
    limit: int = 5,
) -> list[str]:
    """Select distinct, source-grounded risk or growth passages."""
    if category not in {"risk", "growth"}:
        raise ValueError("Category must be either 'risk' or 'growth'.")

    scored: list[tuple[int, str, str]] = []

    for heading, paragraph in paragraphs:
        paragraph_lower = paragraph.casefold()

        if not any(term in paragraph_lower for term in terms):
            continue

        if category == "risk":
            if not _is_qualifying_risk(heading, paragraph):
                continue
        else:
            if not _is_qualifying_growth(heading, paragraph):
                continue

        score = score_paragraph(heading, paragraph, terms, category)
        scored.append((score, heading, paragraph))

    # Strongest evidence first, while retaining deterministic ordering.
    scored.sort(key=lambda item: item[0], reverse=True)

    findings: list[str] = []
    selected_source_paragraphs: list[str] = []
    seen_keys: set[str] = set()
    seen_labels: set[str] = set()

    for _, heading, paragraph in scored:
        excerpt = make_source_excerpt(paragraph)
        if not excerpt:
            continue

        label = infer_finding_label(heading, paragraph, category)
        key = normalize_for_comparison(excerpt)

        # Prevent multiple passages describing the same risk category,
        # especially overlapping legal-contingency disclosures.
        if category == "risk" and label in seen_labels:
            continue

        if key in seen_keys or _is_near_duplicate(excerpt, selected_source_paragraphs):
            continue

        seen_keys.add(key)
        seen_labels.add(label)
        selected_source_paragraphs.append(excerpt)
        findings.append(f"{label}: {excerpt}")

        if len(findings) >= limit:
            break

    return findings


# =========================================================
# 7. RISK AND GROWTH EXTRACTION
# =========================================================

def extract_qualitative_insights(
    markdown: str,
    company: str,
    year: int,
) -> tuple[list[str], list[str]]:
    """Extract source-grounded risk factors and growth drivers."""
    paragraphs = extract_paragraphs(markdown)

    print(f"Report paragraphs found for {company} ({year}): {len(paragraphs)}")

    risks = select_qualitative_findings(
        paragraphs=paragraphs,
        terms=RISK_TERMS,
        category="risk",
        limit=5,
    )
    growth = select_qualitative_findings(
        paragraphs=paragraphs,
        terms=GROWTH_TERMS,
        category="growth",
        limit=5,
    )

    print(f"Risk findings extracted: {len(risks)}")
    print(f"Growth findings extracted: {len(growth)}")

    if not risks:
        print(f"No sufficiently relevant risk passages found for {company} ({year}).")
    if not growth:
        print(f"No sufficiently relevant growth passages found for {company} ({year}).")

    return risks, growth


# =========================================================
# 8. FINANCIAL STATEMENT EXTRACTION
# =========================================================

def normalize_table_text(text: str) -> str:
    """Normalize Markdown table text for row matching."""
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[*_`]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().casefold()


def extract_statement_section(markdown: str, heading_pattern: str) -> str:
    """Return a financial statement section."""
    heading = re.search(
        heading_pattern, markdown, flags=re.IGNORECASE | re.MULTILINE
    )
    if not heading:
        return ""

    start = heading.start()
    remainder = markdown[heading.end():]

    for next_heading in re.finditer(r"(?m)^#{1,6}\s+(.+)$", remainder):
        heading_text = normalize_table_text(next_heading.group(1))
        if "in millions" in heading_text:
            continue
        return markdown[start:heading.end() + next_heading.start()]

    return markdown[start:]


def extract_first_number(cell: str) -> Optional[str]:
    """Extract the first reported numeric value from a table cell."""
    cell = re.sub(r"<br\s*/?>", " ", cell, flags=re.IGNORECASE)
    cell = re.sub(r"[*_`]", "", cell)

    match = re.search(
        r"(?<![A-Za-z])\(?\s*-?\s*\$?\s*\d[\d,]*(?:\.\d+)?\s*\)?",
        cell,
    )
    if not match:
        return None

    value = match.group(0).strip().replace("$", "").replace(",", "").replace(" ", "")
    if value.startswith("(") and value.endswith(")"):
        value = "-" + value[1:-1]

    try:
        number = float(value)
    except ValueError:
        return None

    if number.is_integer():
        return f"{int(number):,}"
    return f"{number:,.2f}".rstrip("0").rstrip(".")


def extract_statement_row_value(
    section: str,
    row_labels: list[str],
) -> Optional[str]:
    """Find a financial statement row and return its first data value."""
    normalized_labels = [normalize_table_text(label) for label in row_labels]

    for line in section.splitlines():
        line = line.strip()
        if not line.startswith("|") or line.startswith("|---"):
            continue

        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) < 2:
            continue

        row_label = normalize_table_text(cells[0])
        matches_label = any(
            row_label == label or row_label.startswith(label + " ")
            for label in normalized_labels
        )
        if not matches_label:
            continue

        for value_cell in cells[1:]:
            value = extract_first_number(value_cell)
            if value is not None:
                return value

    return None


def format_reported_value(value: Optional[str]) -> Optional[str]:
    """Attach the unit used by the annual reports."""
    if value is None:
        return None
    return f"${value} million (USD)"


def extract_financial_values(
    company: str,
    year: int,
    retriever: Retriever,
    markdown: Optional[str] = None,
) -> dict:
    """
    Extract financial KPIs directly from Markdown statements.
    Retriever remains in the signature for compatibility.
    """
    if markdown is None:
        markdown = load_markdown_report(company, year)

    operations_section = extract_statement_section(
        markdown,
        r"(?m)^#{1,6}\s+.*(?:CONSOLIDATED\s+STATEMENTS\s+OF\s+OPERATIONS|INCOME\s+STATEMENTS)\b.*$",
    )
    balance_section = extract_statement_section(
        markdown,
        r"(?m)^#{1,6}\s+.*(?:CONSOLIDATED\s+BALANCE\s+SHEETS|BALANCE\s+SHEETS)\b.*$",
    )
    cash_flow_section = extract_statement_section(
        markdown,
        r"(?m)^#{1,6}\s+.*(?:CONSOLIDATED\s+STATEMENTS\s+OF\s+CASH\s+FLOWS|CASH\s+FLOWS\s+STATEMENTS)\b.*$",
    )

    raw_values = {
        "Revenue": extract_statement_row_value(
            operations_section,
            ["Total net sales", "Total revenue", "Total revenues"],
        ),
        "Net Income": extract_statement_row_value(operations_section, ["Net income"]),
        "Operating Income": extract_statement_row_value(
            operations_section, ["Operating income", "Income from operations"]
        ),
        "Cash Flow from Operating Activities": extract_statement_row_value(
            cash_flow_section,
            [
                "Cash generated by operating activities",
                "Net cash from operations",
                "Net cash provided by operating activities",
            ],
        ),
        "Total Assets": extract_statement_row_value(balance_section, ["Total assets"]),
        "Total Liabilities": extract_statement_row_value(
            balance_section, ["Total liabilities"]
        ),
    }

    extracted = {key: format_reported_value(value) for key, value in raw_values.items()}

    print(f"\nFinancial statement extraction for {company} ({year}):")
    for metric, value in extracted.items():
        print(f"{metric}: {value if value is not None else 'Not found in statement table'}")

    missing = [metric for metric, value in extracted.items() if value is None]
    if missing:
        print(
            "Warning: These metrics were not found in the expected financial "
            f"statement tables: {', '.join(missing)}"
        )

    return FinancialMetrics.model_validate(extracted).model_dump(by_alias=True)


# =========================================================
# 9. MAIN EXTRACTION FUNCTION
# =========================================================

def extract_financial_metrics(
    company: str,
    year: int,
    retriever: Retriever,
) -> dict:
    """Extract financial KPIs, risk factors and growth drivers."""
    print(f"Extracting metrics for {company} ({year})...")

    try:
        markdown = load_markdown_report(company, year)
    except Exception as error:
        print(f"Could not load Markdown report: {error}")
        financial_metrics = FinancialMetrics().model_dump(by_alias=True)
        risks = []
        growth = []
    else:
        financial_metrics = extract_financial_values(
            company=company,
            year=year,
            retriever=retriever,
            markdown=markdown,
        )
        risks, growth = extract_qualitative_insights(markdown, company, year)

    result = {
        **financial_metrics,
        "Top Risk Factors": risks,
        "Top Growth Drivers": growth,
    }

    print(f"Extraction completed for {company} ({year})")
    print(f"Risk factors: {len(risks)}")
    print(f"Growth drivers: {len(growth)}")
    return result
