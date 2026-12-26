
from io import BytesIO
import re
from xml.sax.saxutils import escape

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    KeepTogether,
)

from database.postgres_sql import get_engine
from routes.chat import parse_financial_number


router = APIRouter(prefix="/api/reports", tags=["Financial Reports"])

ALLOWED_COMPANIES = {
    "apple": "Apple",
    "microsoft": "Microsoft",
    "tesla": "Tesla",
}


def format_value(value):
    """Format financial values without removing significant zeros."""

    number = parse_financial_number(value)

    if number is None:
        return "Unavailable"

    formatted = f"{number:,.2f}"

    if formatted.endswith(".00"):
        formatted = formatted[:-3]
    elif formatted.endswith("0"):
        formatted = formatted.rstrip("0").rstrip(".")

    return formatted


def format_percentage(numerator, denominator):
    if numerator is None or denominator is None or denominator == 0:
        return "Unavailable"

    return f"{(numerator / denominator) * 100:.2f}%"


def fetch_company_report(company: str, year: int):
    query = text("""
        SELECT DISTINCT ON (LOWER(company))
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
        WHERE LOWER(company) = :company
          AND year = :year
        ORDER BY LOWER(company), created_at DESC, id DESC
    """)

    with get_engine().connect() as connection:
        result = connection.execute(
            query,
            {"company": company.lower(), "year": year},
        ).mappings().first()

    return dict(result) if result else None


def clean_insight_text(value: str) -> str:
    """Remove Markdown formatting while preserving the source wording."""

    value = str(value).strip()

    # Remove Markdown emphasis markers.
    value = re.sub(r"\*\*(.*?)\*\*", r"\1", value)
    value = re.sub(r"__(.*?)__", r"\1", value)
    value = re.sub(r"(?<!\*)\*(?!\*)(.*?)\*(?!\*)", r"\1", value)
    value = re.sub(r"(?<!_)_(?!_)(.*?)_(?!_)", r"\1", value)

    # Remove inline code markers.
    value = re.sub(r"`([^`]*)`", r"\1", value)

    # Remove leading Markdown bullet markers.
    value = re.sub(r"^\s*[-*•]\s*", "", value)

    return value.strip()


def split_insights(value):
    """Convert stored insight text into clean individual paragraphs."""

    if not value:
        return ["No extracted information is available."]

    if isinstance(value, list):
        items = value
    else:
        items = str(value).splitlines()

    cleaned = []

    for item in items:
        item = clean_insight_text(item)

        if item:
            cleaned.append(item)

    return cleaned or ["No extracted information is available."]


def build_pdf(record: dict):
    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=f"{record['company']} Financial Report {record['year']}",
        author="INVESTIQ AI",
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "InvestiqTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=23,
        leading=28,
        textColor=colors.HexColor("#123c30"),
        alignment=TA_CENTER,
        spaceAfter=8,
    )

    subtitle_style = ParagraphStyle(
        "InvestiqSubtitle",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#66736d"),
        alignment=TA_CENTER,
        spaceAfter=18,
    )

    section_style = ParagraphStyle(
        "InvestiqSection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#123c30"),
        spaceBefore=14,
        spaceAfter=8,
        keepWithNext=True,
    )

    body_style = ParagraphStyle(
        "InvestiqBody",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9,
        leading=14,
        textColor=colors.HexColor("#25332c"),
        spaceAfter=7,
        alignment=0,
    )

    bullet_style = ParagraphStyle(
        "InvestiqBullet",
        parent=body_style,
        leftIndent=10,
        firstLineIndent=-8,
        spaceAfter=9,
        leading=14,
    )

    company = escape(str(record["company"]))
    year = escape(str(record["year"]))

    revenue = parse_financial_number(record["revenue"])
    net_income = parse_financial_number(record["net_income"])
    operating_income = parse_financial_number(record["operating_income"])

    financial_rows = [
        ["Financial Metric", "Reported Value"],
        ["Revenue", format_value(record["revenue"])],
        ["Net Income", format_value(record["net_income"])],
        ["Operating Income", format_value(record["operating_income"])],
        ["Operating Cash Flow", format_value(record["cash_flow"])],
        ["Total Assets", format_value(record["total_assets"])],
        ["Total Liabilities", format_value(record["total_liabilities"])],
    ]

    financial_table = Table(
        financial_rows,
        colWidths=[85 * mm, 75 * mm],
        repeatRows=1,
        hAlign="LEFT",
    )

    table_style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#123c30")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f3f7f4")),
        ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#25332c")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#dce5df")),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]

    financial_table.setStyle(TableStyle(table_style))

    margin_rows = [
        ["Calculated Ratio", "Result"],
        ["Net Profit Margin", format_percentage(net_income, revenue)],
        ["Operating Profit Margin", format_percentage(operating_income, revenue)],
    ]

    margin_table = Table(
        margin_rows,
        colWidths=[85 * mm, 75 * mm],
        repeatRows=1,
        hAlign="LEFT",
    )
    margin_table.setStyle(TableStyle(table_style))

    story = [
        Paragraph("INVESTIQ", title_style),
        Paragraph(
            f"Financial Intelligence Report | {company} | {year}",
            subtitle_style,
        ),
        Paragraph("Financial Overview", section_style),
        Paragraph(
            "The following figures were retrieved from the "
            "INVESTIQ PostgreSQL financial_metrics database. "
            "Values retain the units stored in the database.",
            body_style,
        ),
        financial_table,
        Paragraph("Profitability Analysis", section_style),
        margin_table,
        Paragraph("Major Risk Factors", section_style),
    ]

    for item in split_insights(record.get("risk_factors")):
        story.append(
            KeepTogether([
                Paragraph(f"&bull; {escape(item)}", bullet_style),
            ])
        )

    story.append(Paragraph("Growth Drivers", section_style))

    for item in split_insights(record.get("growth_drivers")):
        story.append(
            KeepTogether([
                Paragraph(f"&bull; {escape(item)}", bullet_style),
            ])
        )

    story.extend([
        Spacer(1, 12),
        Paragraph(
            "<b>Source:</b> PostgreSQL financial_metrics table.",
            body_style,
        ),
        Paragraph(
            "This report presents historical financial information "
            "and calculated ratios. It is not investment advice or "
            "a prediction of future performance.",
            body_style,
        ),
    ])

    document.build(story)
    buffer.seek(0)

    return buffer


@router.get("/{company}/{year}/pdf")
def download_company_report(company: str, year: int):

    company_key = company.strip().lower()

    if company_key not in ALLOWED_COMPANIES:
        raise HTTPException(
            status_code=400,
            detail="Unsupported company. Choose Apple, Microsoft or Tesla.",
        )

    if year < 2000 or year > 2100:
        raise HTTPException(
            status_code=400,
            detail="Invalid financial year.",
        )

    try:
        record = fetch_company_report(company_key, year)

        if not record:
            raise HTTPException(
                status_code=404,
                detail=f"No financial report found for {company} ({year}).",
            )

        pdf_buffer = build_pdf(record)

        filename = f"INVESTIQ_{company_key.title()}_{year}_Report.pdf"

        return StreamingResponse(
            pdf_buffer,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"'
            },
        )

    except HTTPException:
        raise

    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503,
            detail="Unable to retrieve report data from PostgreSQL.",
        ) from exc

    except Exception as exc:
        print(f"PDF generation error: {exc}")

        raise HTTPException(
            status_code=500,
            detail="Unable to generate the PDF report.",
        ) from exc
