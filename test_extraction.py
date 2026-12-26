
from rag.kpi_extractor_rag import (
    load_markdown_report,
    extract_qualitative_insights,
)

companies = ["Apple", "Microsoft", "Tesla"]

for company in companies:
    print("\n" + "=" * 60)
    print(company.upper())

    report = load_markdown_report(company, 2024)
    risks, growth = extract_qualitative_insights(
        report, company, 2024
    )

    print("\nRISKS:")
    for item in risks:
        print("-", item)

    print("\nGROWTH:")
    for item in growth:
        print("-", item)
