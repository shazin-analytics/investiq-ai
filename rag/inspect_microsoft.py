
from pathlib import Path

file_path = Path("data/markdown/2024_Microsoft.md")
content = file_path.read_text(encoding="utf-8")

search_terms = [
    "CONSOLIDATED STATEMENTS OF INCOME",
    "Total revenue",
    "Net income",
    "Operating income",
    "Cash flows from operations",
    "Total assets",
    "Total liabilities"
]

for term in search_terms:
    print("\n" + "=" * 80)
    print(f"SEARCHING FOR: {term}")
    print("=" * 80)

    position = content.lower().find(term.lower())

    if position == -1:
        print("Not found.")
        continue

    print(content[max(0, position - 500):position + 1500])
