
from fastapi import APIRouter, HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from database.postgres_sql import get_engine


router = APIRouter(
    prefix="/api",
    tags=["Dashboard"]
)


@router.get("/metrics")
def get_financial_metrics():
    """Retrieve financial metrics from PostgreSQL."""

    try:
        engine = get_engine()

        with engine.connect() as connection:
            result = connection.execute(
                text("""
                    SELECT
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
                    FROM financial_metrics
                    ORDER BY company, year;
                """)
            )

            rows = result.mappings().all()

        return {
            "total_records": len(rows),
            "metrics": [dict(row) for row in rows]
        }

    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503,
            detail="Unable to retrieve financial metrics from PostgreSQL."
        ) from exc
