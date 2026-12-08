"""Retrieval recall on paraphrased questions (not the exact QA test wording)."""
from __future__ import annotations

from app.vectorstore import Store

# (question, expected label or section prefix, expected PDF page)
CASES = [
    ("Which algorithms struggle with very large datasets?", "Table A.1.1", 47),
    ("What regulariser can remove features by zeroing coefficients?", "Table 3.5.1", 18),
    ("How are model weights moved against the gradient?", "Definition 2.3.2", 13),
    ("Where does the book show the sigmoid curve?", "Figure 4.1.1", 21),
    ("Diagram where every example validates exactly once", "Figure 5.2.1", 25),
    ("Comparison of predicted against actual classes", "Table 5.3.1", 25),
    ("Which kernels are available and what do they change?", "Table 7.3.1", 36),
    ("Picture of k-means centroids over several rounds", "Figure 9.1.1", 43),
    ("A bagged ensemble of trees that randomly selects features", "Definition 7.2.1", 34),
    ("How does the book use a naive Bayes classifier?", "Definition 6.2.1", 30),
]


def main() -> None:
    store = Store.load()
    failures = []
    print("RETRIEVAL CHECKS (recall@10)")
    for question, expected, page in CASES:
        hits = store.search(question, 10)
        labels = {h["label"] for h in hits}
        pages = {h["page"] for h in hits}
        ok = expected in labels and page in pages
        print(f"  {'PASS' if ok else 'FAIL'}  {question} -> {expected} / p{page}")
        if not ok:
            failures.append(question)
    print(f"\nRETRIEVAL: {len(CASES) - len(failures)}/{len(CASES)} correct")
    if len(failures) > 2:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
