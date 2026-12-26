
from decimal import Decimal

from fastapi import APIRouter, HTTPException
from sqlalchemy import text, bindparam
from sqlalchemy.exc import SQLAlchemyError

from database.postgres_sql import get_engine
from routes.chat import parse_financial_number


router = APIRouter(
    prefix="/api",
    tags=["Company Comparison"]
)


# ==========================================
# COMPANY SELECTION AND VALIDATION
# ==========================================

def get_selected_companies(companies: str) -> list[str]:
    return list(dict.fromkeys(
        company.strip()
        for company in companies.split(",")
        if company.strip()
    ))


def validate_companies(selected_companies: list[str]):
    if not selected_companies:
        raise HTTPException(
            status_code=400,
            detail="Select at least one company."
        )

    if len(selected_companies) > 3:
        raise HTTPException(
            status_code=400,
            detail="You can compare up to three companies."
        )


# ==========================================
# FETCH FINANCIAL DATA
# ==========================================

def fetch_comparison_data(
    selected_companies: list[str],
    year: int
):
    query = text("""
        SELECT DISTINCT ON (LOWER(company))
            company,
            year,
            revenue,
            net_income,
            operating_income,
            cash_flow,
            total_assets,
            total_liabilities
        FROM financial_metrics
        WHERE LOWER(company) IN :companies
          AND year = :year
        ORDER BY LOWER(company), created_at DESC, id DESC;
    """).bindparams(
        bindparam("companies", expanding=True)
    )

    with get_engine().connect() as connection:
        rows = connection.execute(
            query,
            {
                "companies": [
                    company.lower()
                    for company in selected_companies
                ],
                "year": year
            }
        ).mappings().all()

    return [dict(row) for row in rows]


# ==========================================
# FINANCIAL FORMATTING
# ==========================================

def get_number(value):
    parsed_value = parse_financial_number(value)

    if parsed_value is None:
        return None

    return Decimal(str(parsed_value))


def format_number(value):
    if value is None:
        return "Unavailable"

    formatted = f"{value:,.2f}"

    if formatted.endswith("00"):
        formatted = formatted[:-3]
    elif formatted.endswith("0"):
        formatted = formatted[:-1]

    return formatted


def format_percentage(value):
    if value is None:
        return "Unavailable"

    return f"{value:.2f}%"


# ==========================================
# CALCULATE COMPANY METRICS
# ==========================================

def prepare_company_metrics(records: list[dict]) -> list[dict]:

    metrics = []

    for record in records:

        revenue = get_number(record["revenue"])
        net_income = get_number(record["net_income"])
        operating_income = get_number(record["operating_income"])
        cash_flow = get_number(record["cash_flow"])
        total_assets = get_number(record["total_assets"])
        total_liabilities = get_number(record["total_liabilities"])

        def calculate_ratio(numerator, denominator):
            if (
                numerator is None
                or denominator is None
                or denominator == 0
            ):
                return None

            return (numerator / denominator) * Decimal("100")

        metrics.append({
            "company": record["company"],
            "year": record["year"],
            "revenue": revenue,
            "net_income": net_income,
            "operating_income": operating_income,
            "cash_flow": cash_flow,
            "total_assets": total_assets,
            "total_liabilities": total_liabilities,
            "net_profit_margin": calculate_ratio(
                net_income, revenue
            ),
            "operating_profit_margin": calculate_ratio(
                operating_income, revenue
            ),
            "cash_flow_to_net_income": calculate_ratio(
                cash_flow, net_income
            ),
            "liabilities_to_assets": calculate_ratio(
                total_liabilities, total_assets
            )
        })

    return metrics


# ==========================================
# FIND HIGHEST AND LOWEST VALUES
# ==========================================

def get_extremes(metrics: list[dict], key: str):

    available = [
        (item["company"], item[key])
        for item in metrics
        if item[key] is not None
    ]

    if not available:
        return None, None

    highest_value = max(value for _, value in available)
    lowest_value = min(value for _, value in available)

    highest_companies = [
        company
        for company, value in available
        if value == highest_value
    ]

    lowest_companies = [
        company
        for company, value in available
        if value == lowest_value
    ]

    return (
        (highest_companies, highest_value),
        (lowest_companies, lowest_value)
    )


def build_extreme_statement(
    label: str,
    metrics: list[dict],
    key: str,
    percentage: bool = False
) -> str:

    highest, lowest = get_extremes(metrics, key)

    if highest is None:
        return f"- **{label}:** Data unavailable."

    formatter = format_percentage if percentage else format_number

    highest_names, highest_value = highest
    lowest_names, lowest_value = lowest

    highest_text = ", ".join(highest_names)
    lowest_text = ", ".join(lowest_names)

    return (
        f"- **{label}:** Highest — {highest_text} "
        f"({formatter(highest_value)}); "
        f"lowest — {lowest_text} "
        f"({formatter(lowest_value)})."
    )


# ==========================================
# GENERATE DETERMINISTIC COMPARISON REPORT
# ==========================================

def generate_comparison_report(
    records: list[dict],
    year: int
) -> str:

    metrics = prepare_company_metrics(records)

    # Company financial figures

    financial_fields = [
        ("Revenue", "revenue"),
        ("Net income", "net_income"),
        ("Operating income", "operating_income"),
        ("Operating cash flow", "cash_flow"),
        ("Total assets", "total_assets"),
        ("Total liabilities", "total_liabilities")
    ]

    report = [
        f"# Financial Comparison — {year}",
        "",
        "All financial figures below are retrieved from PostgreSQL.",
        "Values are displayed in the same units as the database.",
        "",
        "## Financial Metrics",
        "",
        "| Company | Revenue | Net Income | Operating Income | Operating Cash Flow | Total Assets | Total Liabilities |",
        "|---|---:|---:|---:|---:|---:|---:|"
    ]

    for item in metrics:
        report.append(
            f"| {item['company']} "
            f"| {format_number(item['revenue'])} "
            f"| {format_number(item['net_income'])} "
            f"| {format_number(item['operating_income'])} "
            f"| {format_number(item['cash_flow'])} "
            f"| {format_number(item['total_assets'])} "
            f"| {format_number(item['total_liabilities'])} |"
        )

    # Calculated financial ratios

    report.extend([
        "",
        "## Financial Ratios",
        "",
        "| Company | Net Profit Margin | Operating Profit Margin | Operating Cash Flow / Net Income | Liabilities / Total Assets |",
        "|---|---:|---:|---:|---:|"
    ])

    for item in metrics:
        report.append(
            f"| {item['company']} "
            f"| {format_percentage(item['net_profit_margin'])} "
            f"| {format_percentage(item['operating_profit_margin'])} "
            f"| {format_percentage(item['cash_flow_to_net_income'])} "
            f"| {format_percentage(item['liabilities_to_assets'])} |"
        )

    # Deterministic comparison findings

    report.extend([
        "",
        "## Revenue Comparison",
        build_extreme_statement(
            "Revenue", metrics, "revenue"
        ),
        "",
        "## Profitability",
        build_extreme_statement(
            "Net income", metrics, "net_income"
        ),
        build_extreme_statement(
            "Operating income", metrics, "operating_income"
        ),
        build_extreme_statement(
            "Net profit margin", metrics,
            "net_profit_margin", True
        ),
        build_extreme_statement(
            "Operating profit margin", metrics,
            "operating_profit_margin", True
        ),
        "",
        "## Cash Flow",
        build_extreme_statement(
            "Operating cash flow", metrics, "cash_flow"
        ),
        build_extreme_statement(
            "Operating cash flow / net income",
            metrics, "cash_flow_to_net_income", True
        ),
        "",
        "## Financial Position",
        build_extreme_statement(
            "Total assets", metrics, "total_assets"
        ),
        build_extreme_statement(
            "Total liabilities", metrics, "total_liabilities"
        ),
        build_extreme_statement(
            "Liabilities / total assets",
            metrics, "liabilities_to_assets", True
        ),
        "",
        "## Overall Findings",
        (
            "The comparisons above identify the highest and lowest "
            "reported figures and calculated ratios among the selected "
            "companies. A higher or lower individual metric does not, "
            "by itself, establish that a company is a better investment "
            "or has a stronger overall financial position."
        )
    ])

    return "\n".join(report)


# ==========================================
# COMPANY COMPARISON API
# ==========================================

@router.get("/comparison")
def compare_companies(
    companies: str = "Apple,Microsoft,Tesla",
    year: int = 2024
):

    selected_companies = get_selected_companies(companies)
    validate_companies(selected_companies)

    try:
        rows = fetch_comparison_data(
            selected_companies,
            year
        )

        return {
            "year": year,
            "requested_companies": selected_companies,
            "companies_found": len(rows),
            "comparison": rows
        }

    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503,
            detail="Unable to retrieve comparison data from PostgreSQL."
        ) from exc


# ==========================================
# COMPARISON INSIGHTS API
# ==========================================

@router.get("/comparison/insights")
def generate_comparison_insights(
    companies: str = "Apple,Microsoft,Tesla",
    year: int = 2024
):

    selected_companies = get_selected_companies(companies)
    validate_companies(selected_companies)

    try:
        records = fetch_comparison_data(
            selected_companies,
            year
        )

        if not records:
            raise HTTPException(
                status_code=404,
                detail="No financial records found for the selected companies."
            )

        insights = generate_comparison_report(
            records,
            year
        )

        return {
            "year": year,
            "companies": [
                record["company"] for record in records
            ],
            "insights": insights,
            "source": "PostgreSQL financial_metrics",
            "calculation": (
                "All comparison findings and financial ratios "
                "are calculated deterministically using Python."
            )
        }

    except HTTPException:
        raise

    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503,
            detail="Unable to retrieve financial data from PostgreSQL."
        ) from exc

    except Exception as exc:
        print(f"Comparison report error: {exc}")

        raise HTTPException(
            status_code=500,
            detail="Unable to generate the financial comparison report."
        ) from exc
