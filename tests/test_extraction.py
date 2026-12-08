"""Golden checks on PDF extraction (run with: python -m tests.test_extraction)."""
from __future__ import annotations

from collections import Counter

from app import config
from app.chunking import build_chunks
from app.extraction import extract_all, extract_formulas

failures: list[str] = []


def check(name: str, condition: bool) -> None:
    print(f"  {'PASS' if condition else 'FAIL'}  {name}")
    if not condition:
        failures.append(name)


def main() -> None:
    blocks = extract_all()
    chunks = build_chunks(blocks)
    formulas = extract_formulas()
    by_type = Counter(b.type for b in blocks)

    print("EXTRACTION CHECKS")
    check("15 tables", by_type["table"] == 15)
    check("18 figures", by_type["figure"] == 18)
    check("4 numbered formulas extracted", len(formulas) == 4
          and {f["number"] for f in formulas} == {"2.2.1", "2.3.1", "3.1.1", "4.1.1"})
    check("all blocks have a PDF page in 5..48",
          all(config.FIRST_PDF_PAGE <= b.page <= config.LAST_PDF_PAGE for b in blocks))
    check("every table/figure has number, caption, section and page",
          all(b.label and b.caption and b.section and b.page
              for b in blocks if b.type in {"table", "figure"}))
    check("table and figure labels are unique",
          len({b.label for b in blocks if b.type in {"table", "figure"}}) == 33)
    check("no empty sections", all(b.section for b in blocks))
    check("chunking keeps tables/figures atomic",
          sum(c.type == "table" for c in chunks) == 15
          and sum(c.type == "figure" for c in chunks) == 18)

    table_a = next(b for b in blocks if b.label == "Table A.1.1")
    check("Table A.1.1 keeps both slow algorithms",
          "k-nearest" in table_a.text.lower() and "kernel svm" in table_a.text.lower()
          and "slow" in table_a.text.lower())
    table_ridge = next(b for b in blocks if b.label == "Table 3.5.1")
    check("Table 3.5.1 distinguishes ridge from lasso",
          "ridge" in table_ridge.text.lower() and "lasso" in table_ridge.text.lower()
          and "exactly to zero" in table_ridge.text.lower())

    tree = next(b for b in blocks if b.label == "Figure 7.1.1")
    check("Figure 7.1.1 keeps the drawn tree text",
          all(part in tree.text for part in ("Income above 40k?", "Has guarantor?",
                                             "Debt ratio above 0.45?", "Approve", "Reject")))
    check("Figure 7.1.1 cited to section 7.1, page 33",
          tree.section.startswith("7.1") and tree.page == 33)

    worked = [b for b in blocks if b.type == "worked_example"
              and "house prices" in b.text.lower()]
    check("house-price worked example retains its constants",
          len(worked) == 1 and all(s in worked[0].text for s in
                                   ("intercept of 40", "2.1", "1.5")))

    print(f"\nEXTRACTION: {len(failures)} failures")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
