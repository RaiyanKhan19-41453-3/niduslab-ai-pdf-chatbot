# Test report

Run with `docker compose --profile tools run --rm tests`.
Provider during the reported run: **`none`** (no API key — the deterministic
no-key answerer). 26 questions, all run through `POST /ask` in the real app.

## Results

| Category | Correct | Total |
|---|---:|---:|
| Text (definitions / explanations) | 5 | 5 |
| Tables | 5 | 5 |
| Figures | 5 | 5 |
| Calculations | 6 | 6 |
| Not in the book ("I don't know") | 5 | 5 |
| **Total** | **26** | **26** |

A question counts as correct only if the answer contains the expected facts
**and** the `sources` list contains the expected page (and label where stated).
Full question-by-question output is in `index/test_results.json`.

The four questions from the task brief were included:

- "Which algorithms are slow to scale to big data?" → k-nearest neighbours and
  kernel SVM, `Table A.1.1`, p. 47.
- "Loan tree: income above 40k, debt ratio 0.5. Approve?" → **Reject** by
  following the yes/yes path in `Figure 7.1.1`, p. 33.
- "House-price model: 70 m², 5 years old. Price?" → 179.5 thousand dollars
  ($179,500), worked example p. 16.
- "Does ridge regression set weights to exactly zero?" → **No**; only lasso
  does, `Table 3.5.1`, p. 18.

## Mistakes the tool made (found while testing, then fixed)

1. **Table and figure questions returned HTTP 500.** The index serialized
   chunks without the `raw_lines` field, but the table/figure answerers read
   that field. It only showed up when I ran the suite, because text questions
   never touch it. Fixed by carrying `raw_lines` through `Chunk.as_dict()` and
   rebuilding the index.

2. **"What is the capital of France?" was answered from the book.** Stopwords
   were indexed, so BM25 matched "the", "is" and "of" in almost every chunk
   and the confidence threshold never fired. Fixed by indexing content words
   only and requiring either real keyword overlap or a low dense score before
   answering. The five out-of-book questions now return an empty sources list.

3. **"Which algorithms are slow to scale to big data?" returned
   `ability | scaling | big data`.** Table A.1.1 has a wrapped header
   ("Interpret-" / "ability") and wrapped cells; the header fragment was being
   scored as a data row. Fixed by detecting wrapped headers, rejoining wrapped
   cells to their row, and selecting whole rows by the value in the "Scales to
   big data" column.

4. **"Does ridge regression set weights to exactly zero?" answered "Yes".**
   The yes/no shortcut took the first `yes` cell it saw, which belonged to a
   different row ("Direct formula available"). Fixed by first choosing the row
   whose wording matches the question, then choosing the column whose header
   matches the subject ("Ridge"). It now answers "No" and shows the lasso cell.

5. **The loan-tree question followed the wrong branch.** The regex looked for
   lowercase "income above" in the figure text, where it is capitalised, and
   crashed. After lowercasing, "income above 40k" was compared numerically as
   `40 > 40 = false`, so the tool reported the guarantor branch. Fixed by
   treating "above 40k" as an assertion of that branch, then checking the debt
   threshold; it now reports `income -> yes; debt 0.5 > 0.45 -> yes; Reject`.

## What is still weak

- The no-key answerer is deliberately extractive: it is precise but not as
  conversational as an LLM. With `LLM_PROVIDER=gemini` or a local Ollama model,
  answers are phrased better but depend on that model following the grounding
  prompt; the suite should be re-run whenever the provider changes.
- Figures whose meaning lives only in the drawing (not in text or caption),
  such as the exact shape of the ROC curves, are only searchable through their
  caption. No vision model is used at runtime.
- Table answers reproduce rows with header names; wrapped cells are rejoined
  but a few long cells still appear as two fragments.
- The confidence rule is simple. A question that uses only synonyms of book
  wording may be rejected as "I don't know"; a paraphrase test with an LLM
  provider is the next thing I would add.
