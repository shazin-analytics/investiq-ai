
from sqlalchemy import text

from database.postgres_sql import get_engine


def format_list(value) -> str | None:
    """Convert extracted findings into database-friendly text."""

    if value is None:
        return None

    if isinstance(value, list):
        return "\n".join(str(item) for item in value)

    return str(value)


def get_metric(metrics: dict, display_name: str, key: str):
    """Support both aliased and Python field names."""

    if display_name in metrics:
        return metrics[display_name]

    return metrics.get(key)


def save_metrics(company: str, year: int, metrics: dict) -> None:
    """Update only the latest company/year record or insert a new one."""

    engine = get_engine()

    params = {
        "company": company,
        "year": year,
        "revenue": get_metric(metrics, "Revenue", "revenue"),
        "net_income": get_metric(metrics, "Net Income", "net_income"),
        "operating_income": get_metric(
            metrics, "Operating Income", "operating_income"
        ),
        "cash_flow": get_metric(
            metrics,
            "Cash Flow from Operating Activities",
            "cash_flow",
        ),
        "total_assets": get_metric(metrics, "Total Assets", "total_assets"),
        "total_liabilities": get_metric(
            metrics, "Total Liabilities", "total_liabilities"
        ),
        "risk_factors": format_list(
            get_metric(metrics, "Top Risk Factors", "risk_factors")
        ),
        "growth_drivers": format_list(
            get_metric(metrics, "Top Growth Drivers", "growth_drivers")
        ),
    }

    with engine.begin() as connection:

        latest_record = connection.execute(
            text("""
                SELECT id
                FROM financial_metrics
                WHERE company = :company AND year = :year
                ORDER BY created_at DESC, id DESC
                LIMIT 1
            """),
            {
                "company": company,
                "year": year,
            },
        ).mappings().first()

        if latest_record:
            connection.execute(
                text("""
                    UPDATE financial_metrics
                    SET
                        revenue = COALESCE(:revenue, revenue),
                        net_income = COALESCE(:net_income, net_income),
                        operating_income = COALESCE(
                            :operating_income, operating_income
                        ),
                        cash_flow = COALESCE(:cash_flow, cash_flow),
                        total_assets = COALESCE(:total_assets, total_assets),
                        total_liabilities = COALESCE(
                            :total_liabilities, total_liabilities
                        ),
                        risk_factors = COALESCE(:risk_factors, risk_factors),
                        growth_drivers = COALESCE(
                            :growth_drivers, growth_drivers
                        )
                    WHERE id = :record_id
                """),
                {
                    **params,
                    "record_id": latest_record["id"],
                },
            )

            action = f"Updated record ID {latest_record['id']}"

        else:
            connection.execute(
                text("""
                    INSERT INTO financial_metrics (
                        company,
                        year,
                        revenue,
                        net_income,
                        operating_income,
                        cash_flow,
                        total_assets,
                        total_liabilities,
                        risk_factors,
                        growth_drivers
                    )
                    VALUES (
                        :company,
                        :year,
                        :revenue,
                        :net_income,
                        :operating_income,
                        :cash_flow,
                        :total_assets,
                        :total_liabilities,
                        :risk_factors,
                        :growth_drivers
                    )
                """),
                params,
            )

            action = "Inserted new record"

    print(f"{action} for {company} {year}.")
